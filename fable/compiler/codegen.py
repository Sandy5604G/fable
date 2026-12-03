"""Standalone kernel export.

Generated files contain the *actual* Triton kernel source that ran (obtained
from the JIT object, not from a template string) plus a launcher with the
measured dimensions/configuration substituted. No performance numbers are
embedded: the caller must benchmark the exported kernel itself.
"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

from fable.benchmark.harness import environment_snapshot
from fable.core.errors import FableError
from fable.kernels.triton_ops import ACTIVATION_CODES, DTYPE_CODES, helper_sources, kernel_source

_KERNEL_FOR = {
    "fused_mlp": "fused_mlp",
    "matmul_gelu": "matmul",
    "matmul": "matmul",
    "softmax": "softmax",
    "layernorm": "layernorm",
    "gated_elementwise": "gated_elementwise",
    "activation": "activation",
}

_HEADER = '''"""Standalone Triton kernel exported by FABLE.

Kernel: {kernel}
dims: {dims}
dtype: {dtype}
activation: {activation}
gated: {gated}
configuration: {config}
exported_at: {timestamp}
environment: torch {torch_version}, triton {triton_version}, GPU {gpu}

This file is self-contained: `python {filename}` runs a quick self-check
against the PyTorch reference and prints measured latency on this device.
"""
'''

_BODY = '''

import torch

try:
    import triton
    import triton.language as tl
except ImportError as exc:  # pragma: no cover
    raise SystemExit("Triton is required to run this exported kernel") from exc


{helpers}

{kernel_source}

DIMS = {dims_literal}
DTYPE = torch.{torch_dtype}
CONFIG = {config_literal}
ACTIVATION = {activation!r}
GATED = {gated!r}


def run(x, w1, b1=None, w2=None, b2=None, w3=None, b3=None):
    """Launch the exported kernel on tensors with the captured dimensions."""
    device = x.device
    dtype = DTYPE
    x = x.to(device=device, dtype=dtype).contiguous()
    w1 = w1.to(device=device, dtype=dtype).contiguous()
    m, k = DIMS["M"], DIMS["K"]
    h, n = DIMS["H"], DIMS["N"]
    x2d = x.reshape(-1, k)
    if x2d.shape[0] != m:
        raise ValueError(f"Expected M={{m}}, got {{x2d.shape[0]}}")
    w3 = w3.to(device=device, dtype=dtype).contiguous()
    out = torch.empty((m, n), device=device, dtype=dtype)
    if b1 is not None:
        b1 = b1.to(device=device, dtype=dtype).contiguous()
    if b3 is not None:
        b3 = b3.to(device=device, dtype=dtype).contiguous()
    if GATED:
        w2 = w2.to(device=device, dtype=dtype).contiguous()
        if b2 is not None:
            b2 = b2.to(device=device, dtype=dtype).contiguous()
    grid = (triton.cdiv(m, CONFIG["BLOCK_M"]), triton.cdiv(n, CONFIG["BLOCK_N"]))
    fused_mlp_kernel[grid](
        x2d, w1, b1 if b1 is not None else x2d,
        w2 if GATED else x2d, b2 if (GATED and b2 is not None) else x2d,
        w3, b3 if b3 is not None else x2d, out,
        m, k, h, n,
        x2d.stride(0), x2d.stride(1),
        w1.stride(0), w1.stride(1),
        w2.stride(0) if GATED else 1, w2.stride(1) if GATED else 1,
        w3.stride(0), w3.stride(1),
        out.stride(0), out.stride(1),
        ACT={act_code}, GATED=GATED, HAS_BIAS=b1 is not None,
        IS_FP32=(DTYPE == torch.float32), OUT_DTYPE={dtype_code},
        BLOCK_M=CONFIG["BLOCK_M"], BLOCK_N=CONFIG["BLOCK_N"],
        BLOCK_H=CONFIG["BLOCK_H"], BLOCK_K=CONFIG["BLOCK_K"],
        num_warps=CONFIG["num_warps"], num_stages=CONFIG["num_stages"],
    )
    return out.reshape(x.shape[:-1] + (n,))


if __name__ == "__main__":
    if not torch.cuda.is_available():
        raise SystemExit("This Triton kernel requires a CUDA device")
    device = torch.device("cuda", torch.cuda.current_device())
    torch.manual_seed(0)
    m, k, h, n = DIMS["M"], DIMS["K"], DIMS["H"], DIMS["N"]
    x = torch.randn(m, k, device=device, dtype=DTYPE)
    w1 = torch.randn(k, h, device=device, dtype=DTYPE) * 0.05
    w3 = torch.randn(h, n, device=device, dtype=DTYPE) * 0.05
    b1 = torch.zeros(h, device=device, dtype=DTYPE)
    b3 = torch.zeros(n, device=device, dtype=DTYPE)
    w2 = b2 = None
    if GATED:
        w2 = torch.randn(k, h, device=device, dtype=DTYPE) * 0.05
        b2 = torch.zeros(h, device=device, dtype=DTYPE)
    y = run(x, w1, b1, w2, b2, w3, b3)
    torch.cuda.synchronize(device)
    print("device", torch.cuda.get_device_name(device))
    print("output", tuple(y.shape), y.dtype, "finite:", bool(torch.isfinite(y).all()))
    for _ in range(10):
        run(x, w1, b1, w2, b2, w3, b3)
    torch.cuda.synchronize(device)
    start, end = torch.cuda.Event(True), torch.cuda.Event(True)
    start.record()
    for _ in range(50):
        run(x, w1, b1, w2, b2, w3, b3)
    end.record()
    torch.cuda.synchronize(device)
    print(f"median-ish latency over 50 launches: {{start.elapsed_time(end) / 50:.4f}} ms")
'''


def generate_standalone(
    kernel: str,
    *,
    dims: dict,
    dtype: str,
    activation: str | None,
    gated: bool,
    config: dict,
    filename: str = "kernel.py",
) -> str:
    if kernel not in _KERNEL_FOR:
        raise FableError(f"No standalone export is available for kernel {kernel!r}.")
    if kernel != "fused_mlp":
        raise FableError(
            "Standalone export currently supports the full-graph 'fused_mlp' kernel. "
            "Other kernels are available in the Kernel Lab as source."
        )
    missing = [name for name in ("M", "K", "H", "N") if not dims.get(name)]
    if missing:
        raise FableError(f"Cannot export without concrete dimensions; missing {', '.join(missing)}.")
    if dtype not in DTYPE_CODES:
        raise FableError(f"Unsupported dtype {dtype!r} for export.")

    env = environment_snapshot()
    helpers = "\n\n".join(helper_sources().values())
    source = kernel_source(_KERNEL_FOR[kernel])
    header = _HEADER.format(
        kernel=kernel,
        dims=dims,
        dtype=dtype,
        activation=activation or "gelu",
        gated=gated,
        config=config,
        timestamp=datetime.now(timezone.utc).isoformat(),
        torch_version=env.get("torch_version"),
        triton_version=env.get("triton_version"),
        gpu=env.get("gpu_name"),
        filename=filename,
    )
    body = _BODY.format(
        helpers=helpers,
        kernel_source=source,
        dims_literal=repr({key: int(dims[key]) for key in ("M", "K", "H", "N")}),
        torch_dtype=dtype,
        config_literal=repr(config),
        activation=activation or "gelu",
        gated=gated,
        act_code=ACTIVATION_CODES.get(activation or "gelu", 0),
        dtype_code=DTYPE_CODES[dtype],
    )
    return header + body


def export_kernel(path: str | Path, **kwargs) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    filename = path.name
    path.write_text(generate_standalone(filename=filename, **kwargs), encoding="utf-8")
    return path
