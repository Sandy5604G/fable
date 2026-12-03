"""Occupancy and resource estimation.

Triton compiles kernels itself, so register usage is only known after
compilation. When available, measured values from Triton are reported with
``source: "triton"``; otherwise FABLE reports estimates explicitly.
"""

from __future__ import annotations

from fable.core.device import get_gpu_info
from fable.ir import DTYPE_BYTES
from fable.kernels.triton_ops import last_compiled_metadata


def smem_estimate(config: dict, dtype: str, gated: bool, stages: int | None = None) -> dict:
    bm = int(config.get("BLOCK_M", 64))
    bn = int(config.get("BLOCK_N", 64))
    bh = int(config.get("BLOCK_H", 64))
    bk = int(config.get("BLOCK_K", 32))
    stages = int(stages or config.get("num_stages", 3))
    bpp = DTYPE_BYTES.get(dtype, 4)

    # Double-buffered A/W1/W2 tiles inside the K loop. W3 is loaded once per
    # hidden tile, so it is not multiplied by the pipeline depth.
    a_tiles = stages * bm * bk * bpp
    w1_tiles = stages * bk * bh * bpp
    w2_tiles = stages * bk * bh * bpp if gated else 0
    w3_tiles = bh * bn * bpp
    total = a_tiles + w1_tiles + w2_tiles + w3_tiles
    return {
        "bytes": int(total),
        "mib": round(total / 2**20, 3),
        "components": {
            "A_stages": int(a_tiles),
            "W1_stages": int(w1_tiles),
            "W2_stages": int(w2_tiles),
            "W3_stages": int(w3_tiles),
        },
        "source": "analytical estimate (Triton may allocate differently)",
    }


def shared_memory_limit(gpu=None) -> int | None:
    """Per-block shared-memory budget Triton can use on this device.

    sm_80+ devices expose an opt-in limit well above the 48 KiB static default;
    Triton launches with that opt-in value, so feasibility must use it. When the
    runtime does not expose either value, the limit is unknown (``None``) rather
    than substituted with a guessed constant.
    """
    gpu = gpu or get_gpu_info()
    if not gpu.available:
        return None
    limit = gpu.shared_memory_per_block_optin or gpu.shared_memory_per_block
    return int(limit) if limit else None


def occupancy_report(config: dict, dtype: str, gated: bool = False, kernel: str = "fused_mlp") -> dict:
    gpu = get_gpu_info()
    smem = smem_estimate(config, dtype, gated)
    limit = shared_memory_limit(gpu)
    measured = last_compiled_metadata(kernel) if gpu.available else None

    blocks_by_smem = None
    utilisation = None
    if limit:
        blocks_by_smem = max(1, int(limit // max(1, smem["bytes"])))
        utilisation = smem["bytes"] / limit * 100.0

    report = {
        "config": config,
        "dtype": dtype,
        "gated": gated,
        "shared_memory_limit_bytes": limit,
        "shared_memory_estimate_bytes": smem["bytes"],
        "shared_memory_estimate_mib": smem["mib"],
        "shared_memory_utilisation_pct": utilisation,
        "blocks_per_sm_by_shared_memory": blocks_by_smem,
        "smem_components": smem["components"],
        "registers_per_thread": None,
        "register_spills": None,
        "measured": False,
        "notes": [
            "Shared-memory and register values are estimates until Triton compilation exposes them.",
            "Fused kernels can lose occupancy to register pressure; FABLE treats this as a measured question, not a guarantee.",
        ],
    }
    if limit is None:
        report["notes"].append(
            "The device did not expose a shared-memory limit; occupancy is unknown and is not estimated."
        )
    if measured:
        report.update(
            {
                "registers_per_thread": measured.get("n_regs"),
                "register_spills": measured.get("n_spills"),
                "measured_shared_memory_bytes": measured.get("shared_memory_bytes"),
                "measured_num_warps": measured.get("num_warps"),
                "measured_num_stages": measured.get("num_stages"),
                "measured": True,
                "notes": ["Register/shared-memory values come from Triton's compiled-kernel metadata."],
            }
        )
    return report


def feasibility(config: dict, dtype: str, gated: bool) -> dict:
    gpu = get_gpu_info()
    smem = smem_estimate(config, dtype, gated)
    limit = shared_memory_limit(gpu)
    if limit is None:
        return {
            "fits": None,
            "reasons": ["The device did not expose a shared-memory limit; feasibility is unknown."],
            "smem": smem,
            "device_limit_bytes": None,
        }
    fits = smem["bytes"] <= limit
    reasons = []
    if not fits:
        reasons.append(
            f"Estimated shared-memory demand ({smem['mib']} MiB) exceeds the device limit "
            f"({limit / 1024:.1f} KiB per block). Reduce BLOCK_H/BLOCK_N or pipeline stages."
        )
    if config.get("num_stages", 3) > 5:
        reasons.append("More than 5 pipeline stages is usually counter-productive on small SMs.")
    return {"fits": fits, "reasons": reasons, "smem": smem, "device_limit_bytes": limit}
