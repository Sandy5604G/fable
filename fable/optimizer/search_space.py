"""Kernel configuration search space construction."""

from __future__ import annotations

from itertools import product

from fable.analysis.occupancy import shared_memory_limit, smem_estimate
from fable.compiler.patterns import FusionCandidate
from fable.core.device import get_gpu_info


def _pow2_values(limit: int, minimum: int = 16, maximum: int = 128) -> list[int]:
    values = []
    value = minimum
    while value <= maximum and value <= max(minimum, limit):
        values.append(value)
        value *= 2
    if not values:
        values = [minimum]
    return values


def build_candidates(candidate: FusionCandidate, *, max_candidates: int = 64) -> tuple[list[dict], dict]:
    dims = candidate.dims or {}
    m = int(dims.get("M") or 128)
    k = int(dims.get("K") or 128)
    h = int(dims.get("H") or 128)
    n = int(dims.get("N") or 128)

    bm_values = _pow2_values(min(128, max(16, 1 << max(4, (m - 1).bit_length()))), maximum=128)
    # BLOCK_N >= N avoids recomputing the gate projection once per N-tile.
    bn_values = _pow2_values(min(1024, max(16, 1 << max(4, (n - 1).bit_length()))), maximum=1024)
    bh_values = _pow2_values(min(256, max(16, 1 << max(4, (h - 1).bit_length()))), maximum=256)
    bk_max = 128 if candidate.dtype in {"float16", "bfloat16"} and k >= 128 else 64
    bk_values = _pow2_values(min(bk_max, max(16, 1 << max(4, (k - 1).bit_length()))), maximum=128)
    warp_values = [4, 8] if m >= 32 else [2, 4]
    stage_values = [2, 3, 4]

    gpu = get_gpu_info()
    device_limit = shared_memory_limit(gpu)
    limit = int(device_limit * 0.90) if device_limit else None

    raw = list(product(bm_values, bn_values, bh_values, bk_values, warp_values, stage_values))
    candidates = []
    pruned_by_smem = 0
    for bm, bn, bh, bk, warps, stages in raw:
        cfg = {
            "BLOCK_M": bm,
            "BLOCK_N": bn,
            "BLOCK_H": bh,
            "BLOCK_K": bk,
            "num_warps": warps,
            "num_stages": stages,
        }
        smem = smem_estimate(cfg, candidate.dtype, candidate.gated)
        if limit is not None and smem["bytes"] > limit:
            pruned_by_smem += 1
            continue
        # Reject configurations whose accumulators are implausibly large for one block.
        if bm * bn > 128 * 128:
            pruned_by_smem += 1
            continue
        candidates.append(cfg)

    def score(cfg: dict) -> tuple:
        area = cfg["BLOCK_M"] * cfg["BLOCK_N"]
        # Accumulator area dominates: 16x1024 tiles spill registers even though they
        # avoid re-reading the second projection per N-tile (measured ~4x slower).
        area_penalty = abs(area - 4096) + (area > 8192) * 8192
        hidden_fit = cfg["BLOCK_H"] if h % cfg["BLOCK_H"] == 0 else 0
        dtype_bk = 1 if (candidate.dtype == "float32") == (cfg["BLOCK_K"] == 32) else 0
        stage_pref = 1 if cfg["num_stages"] == 3 else 0
        warp_pref = 1 if cfg["num_warps"] in (4, 8) else 0
        bn_covers = 1 if cfg["BLOCK_N"] >= n else 0
        return (area_penalty, -hidden_fit, -dtype_bk, -stage_pref, -warp_pref, -bn_covers, cfg["BLOCK_H"], cfg["BLOCK_K"])

    candidates.sort(key=score)
    space = {
        "values": {
            "BLOCK_M": bm_values,
            "BLOCK_N": bn_values,
            "BLOCK_H": bh_values,
            "BLOCK_K": bk_values,
            "num_warps": warp_values,
            "num_stages": stage_values,
        },
        "raw_combinations": len(raw),
        "feasible_combinations": len(candidates),
        "pruned_by_shared_memory": pruned_by_smem,
        "shared_memory_budget_bytes": limit,
        "dtype": candidate.dtype,
        "gated": candidate.gated,
        "dims": {"M": m, "K": k, "H": h, "N": n},
    }
    return candidates[: max(1, max_candidates)], space
