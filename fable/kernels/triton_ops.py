"""Triton kernel implementations.

Design notes
------------
* The fused MLP kernel keeps the hidden activation *entirely* in registers: the
  hidden dimension is processed in BH-sized tiles inside the output tile's
  K-loop, so no hidden tensor is written to global memory.
* All loads and stores are masked for arbitrary M/K/N.
* FP32 ``tl.dot`` uses ``input_precision="ieee"`` so correctness checks are not
  confounded by TF32 rounding. FP16/BF16 use native tensor-core math with FP32
  accumulation.
* Kernels are compiled JIT by Triton; nothing here is a Python stand-in.
"""

from __future__ import annotations

import inspect
from dataclasses import dataclass
from typing import Any

import torch

from fable.core.errors import BackendUnavailableError, CompilationError
from fable.kernels import reference

try:
    import triton
    import triton.language as tl

    TRITON_AVAILABLE = True
except Exception:  # pragma: no cover - environment dependent
    triton = None
    tl = None
    TRITON_AVAILABLE = False

ACTIVATION_CODES = {"gelu": 0, "relu": 1, "silu": 2, "gelu_tanh": 3}
DTYPE_CODES = {"float32": 0, "float16": 1, "bfloat16": 2}


def require_gpu() -> None:
    if not torch.cuda.is_available():
        raise BackendUnavailableError("CUDA is not available; Triton kernels cannot run.")
    if not TRITON_AVAILABLE:
        raise BackendUnavailableError("Triton is not installed; install triton-windows or triton.")


if TRITON_AVAILABLE:

    @triton.jit
    def _activation(x, ACT: tl.constexpr, APPROX: tl.constexpr):
        if ACT == 0:
            return 0.5 * x * (1.0 + tl.math.erf(x * 0.7071067811865476))
        elif ACT == 1:
            return tl.maximum(x, 0.0)
        elif ACT == 2:
            return x * tl.sigmoid(x)
        else:
            return 0.5 * x * (1.0 + tl.tanh(0.7978845608028654 * (x + 0.044715 * x * x * x)))

    @triton.jit
    def _cast_out(x, DTYPE: tl.constexpr):
        if DTYPE == 0:
            return x
        elif DTYPE == 1:
            return x.to(tl.float16)
        else:
            return x.to(tl.bfloat16)

    @triton.jit
    def fused_mlp_kernel(
        x_ptr, w1_ptr, b1_ptr, w2_ptr, b2_ptr, w3_ptr, b3_ptr, out_ptr,
        M, K, H, N,
        stride_xm, stride_xk,
        stride_w1k, stride_w1h,
        stride_w2k, stride_w2h,
        stride_w3h, stride_w3n,
        stride_om, stride_on,
        ACT: tl.constexpr,
        GATED: tl.constexpr,
        HAS_BIAS: tl.constexpr,
        IS_FP32: tl.constexpr,
        OUT_DTYPE: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_H: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        pid_m = tl.program_id(0)
        pid_n = tl.program_id(1)

        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        mask_m = offs_m < M
        mask_n = offs_n < N

        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

        for h0 in range(0, H, BLOCK_H):
            offs_h = h0 + tl.arange(0, BLOCK_H)
            mask_h = offs_h < H

            gate = tl.zeros((BLOCK_M, BLOCK_H), dtype=tl.float32)
            up = tl.zeros((BLOCK_M, BLOCK_H), dtype=tl.float32)

            for k0 in range(0, K, BLOCK_K):
                offs_k = k0 + tl.arange(0, BLOCK_K)
                mask_k = offs_k < K

                a = tl.load(
                    x_ptr + offs_m[:, None] * stride_xm + offs_k[None, :] * stride_xk,
                    mask=mask_m[:, None] & mask_k[None, :],
                    other=0.0,
                )
                w1 = tl.load(
                    w1_ptr + offs_k[:, None] * stride_w1k + offs_h[None, :] * stride_w1h,
                    mask=mask_k[:, None] & mask_h[None, :],
                    other=0.0,
                )
                if IS_FP32:
                    gate = tl.dot(a, w1, acc=gate, input_precision="ieee")
                else:
                    gate = tl.dot(a, w1, acc=gate)

                if GATED:
                    w2 = tl.load(
                        w2_ptr + offs_k[:, None] * stride_w2k + offs_h[None, :] * stride_w2h,
                        mask=mask_k[:, None] & mask_h[None, :],
                        other=0.0,
                    )
                    if IS_FP32:
                        up = tl.dot(a, w2, acc=up, input_precision="ieee")
                    else:
                        up = tl.dot(a, w2, acc=up)

            if HAS_BIAS:
                gate += tl.load(b1_ptr + offs_h, mask=mask_h, other=0.0)[None, :]
                if GATED:
                    up += tl.load(b2_ptr + offs_h, mask=mask_h, other=0.0)[None, :]

            hidden = _activation(gate, ACT, 0)
            if GATED:
                hidden = hidden * up

            w3 = tl.load(
                w3_ptr + offs_h[:, None] * stride_w3h + offs_n[None, :] * stride_w3n,
                mask=mask_h[:, None] & mask_n[None, :],
                other=0.0,
            )
            hidden_cast = _cast_out(hidden, OUT_DTYPE)
            if IS_FP32:
                acc = tl.dot(hidden_cast, w3, acc=acc, input_precision="ieee")
            else:
                acc = tl.dot(hidden_cast, w3, acc=acc)

        if HAS_BIAS:
            acc += tl.load(b3_ptr + offs_n, mask=mask_n, other=0.0)[None, :]

        out_ptrs = out_ptr + offs_m[:, None] * stride_om + offs_n[None, :] * stride_on
        tl.store(out_ptrs, _cast_out(acc, OUT_DTYPE), mask=mask_m[:, None] & mask_n[None, :])

    @triton.jit
    def matmul_kernel(
        a_ptr, b_ptr, c_ptr, bias_ptr,
        M, N, K,
        stride_am, stride_ak,
        stride_bk, stride_bn,
        stride_cm, stride_cn,
        ACT: tl.constexpr,
        DO_ACT: tl.constexpr,
        HAS_BIAS: tl.constexpr,
        IS_FP32: tl.constexpr,
        OUT_DTYPE: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        pid_m = tl.program_id(0)
        pid_n = tl.program_id(1)

        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        mask_m = offs_m < M
        mask_n = offs_n < N

        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        for k0 in range(0, K, BLOCK_K):
            offs_k = k0 + tl.arange(0, BLOCK_K)
            mask_k = offs_k < K
            a = tl.load(
                a_ptr + offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak,
                mask=mask_m[:, None] & mask_k[None, :],
                other=0.0,
            )
            b = tl.load(
                b_ptr + offs_k[:, None] * stride_bk + offs_n[None, :] * stride_bn,
                mask=mask_k[:, None] & mask_n[None, :],
                other=0.0,
            )
            if IS_FP32:
                acc = tl.dot(a, b, acc=acc, input_precision="ieee")
            else:
                acc = tl.dot(a, b, acc=acc)

        if HAS_BIAS:
            acc += tl.load(bias_ptr + offs_n, mask=mask_n, other=0.0)[None, :]

        if DO_ACT:
            acc = _activation(acc, ACT, 0)

        c_ptrs = c_ptr + offs_m[:, None] * stride_cm + offs_n[None, :] * stride_cn
        tl.store(c_ptrs, _cast_out(acc, OUT_DTYPE), mask=mask_m[:, None] & mask_n[None, :])

    @triton.jit
    def gated_elementwise_kernel(
        gate_ptr, up_ptr, out_ptr, n_elements,
        ACT: tl.constexpr,
        OUT_DTYPE: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        pid = tl.program_id(0)
        offsets = pid * BLOCK + tl.arange(0, BLOCK)
        mask = offsets < n_elements
        gate = tl.load(gate_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
        up = tl.load(up_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
        out = _activation(gate, ACT, 0) * up
        tl.store(out_ptr + offsets, _cast_out(out, OUT_DTYPE), mask=mask)

    @triton.jit
    def activation_kernel(
        x_ptr, out_ptr, n_elements,
        ACT: tl.constexpr,
        OUT_DTYPE: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        pid = tl.program_id(0)
        offsets = pid * BLOCK + tl.arange(0, BLOCK)
        mask = offsets < n_elements
        x = tl.load(x_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
        out = _activation(x, ACT, 0)
        tl.store(out_ptr + offsets, _cast_out(out, OUT_DTYPE), mask=mask)

    @triton.jit
    def softmax_kernel(
        x_ptr, out_ptr,
        n_rows, n_cols,
        stride_row,
        OUT_DTYPE: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        row = tl.program_id(0)
        offsets = tl.arange(0, BLOCK_N)
        mask = offsets < n_cols
        x = tl.load(x_ptr + row * stride_row + offsets, mask=mask, other=-float("inf")).to(tl.float32)
        x_max = tl.max(x, axis=0)
        numerator = tl.exp(x - x_max)
        denominator = tl.sum(numerator, axis=0)
        out = numerator / denominator
        tl.store(out_ptr + row * stride_row + offsets, _cast_out(out, OUT_DTYPE), mask=mask)

    @triton.jit
    def layernorm_kernel(
        x_ptr, weight_ptr, bias_ptr, out_ptr,
        n_rows, n_cols,
        stride_row,
        eps,
        AFFINE: tl.constexpr,
        OUT_DTYPE: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        row = tl.program_id(0)
        offsets = tl.arange(0, BLOCK_N)
        mask = offsets < n_cols
        x = tl.load(x_ptr + row * stride_row + offsets, mask=mask, other=0.0).to(tl.float32)
        n = n_cols.to(tl.float32)
        mean = tl.sum(x, axis=0) / n
        centered = tl.where(mask, x - mean, 0.0)
        variance = tl.sum(centered * centered, axis=0) / n
        normalized = centered * tl.rsqrt(variance + eps)
        if AFFINE:
            weight = tl.load(weight_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
            bias = tl.load(bias_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
            normalized = normalized * weight + bias
        tl.store(out_ptr + row * stride_row + offsets, _cast_out(normalized, OUT_DTYPE), mask=mask)


@dataclass
class KernelConfig:
    BLOCK_M: int = 64
    BLOCK_N: int = 64
    BLOCK_H: int = 64
    BLOCK_K: int = 32
    num_warps: int = 4
    num_stages: int = 3

    def as_dict(self) -> dict:
        return {
            "BLOCK_M": self.BLOCK_M,
            "BLOCK_N": self.BLOCK_N,
            "BLOCK_H": self.BLOCK_H,
            "BLOCK_K": self.BLOCK_K,
            "num_warps": self.num_warps,
            "num_stages": self.num_stages,
        }


def _dtype_name(tensor: torch.Tensor) -> str:
    return str(tensor.dtype).replace("torch.", "")


def default_config(m: int, k: int, n: int, dtype: str, gated: bool = False) -> KernelConfig:
    """Conservative default, replaced by measured autotuning when used."""
    bm = min(128, 1 << max(4, min(7, max(0, m - 1).bit_length())))
    bn = min(128, 1 << max(4, min(7, max(0, n - 1).bit_length())))
    # Geometry heuristic, not a device-tuned constant: wide tiles keep the N
    # dimension in one pass even when M is small. Measured autotuning replaces
    # this default per device.
    if bm >= 32:
        bm = 128
    if bn >= 32:
        bn = 128
    bh = 32 if dtype == "float32" else 64
    bk = 64 if dtype in {"float16", "bfloat16"} else 32
    warps = 8 if bm * bn >= 128 * 64 else 4
    return KernelConfig(BLOCK_M=bm, BLOCK_N=bn, BLOCK_H=bh, BLOCK_K=bk, num_warps=warps, num_stages=4)


def _prepare(tensor: torch.Tensor) -> torch.Tensor:
    if not tensor.is_contiguous():
        return tensor.contiguous()
    return tensor


def _validate_dtype(*tensors: torch.Tensor | None) -> str:
    names = {_dtype_name(t) for t in tensors if t is not None}
    if len(names) != 1:
        raise ValueError(f"All tensors must share one dtype; got {sorted(names)}")
    name = names.pop()
    if name not in DTYPE_CODES:
        raise ValueError(f"Unsupported dtype {name}; supported: {sorted(DTYPE_CODES)}")
    return name


def run_fused_mlp(
    x: torch.Tensor,
    w1: torch.Tensor,
    b1: torch.Tensor | None,
    w2: torch.Tensor | None,
    b2: torch.Tensor | None,
    w3: torch.Tensor,
    b3: torch.Tensor | None,
    *,
    activation: str = "gelu",
    gated: bool = False,
    config: KernelConfig | dict | None = None,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    require_gpu()
    if activation not in ACTIVATION_CODES:
        raise ValueError(f"Unsupported activation {activation!r}")
    if gated and (w2 is None):
        raise ValueError("gated=True requires w2")

    x = _prepare(x)
    w1 = _prepare(w1)
    w3 = _prepare(w3)
    if gated:
        w2 = _prepare(w2)
    biases = [b1, b3] + ([b2] if gated else [])
    has_bias = all(b is not None for b in biases)
    if any(b is not None for b in biases) and not has_bias:
        raise ValueError("Bias tensors must be either all present or all absent.")

    if x.ndim < 2:
        raise ValueError("x must have at least 2 dimensions")
    k = x.shape[-1]
    h = w1.shape[1]
    n = w3.shape[1]
    if w1.shape[0] != k or w3.shape[0] != h:
        raise ValueError(f"Shape mismatch: x{tuple(x.shape)} w1{tuple(w1.shape)} w3{tuple(w3.shape)}")
    if gated and w2.shape != w1.shape:
        raise ValueError(f"w2 shape {tuple(w2.shape)} must match w1 shape {tuple(w1.shape)}")

    dtype = _validate_dtype(x, w1, w3, *( [w2] if gated else []), *(biases if has_bias else []))
    original_shape = x.shape
    x2d = x.reshape(-1, k)
    m = x2d.shape[0]

    cfg = config if isinstance(config, KernelConfig) else KernelConfig(**config) if config else default_config(m, k, n, dtype, gated)
    out_tensor = out if out is not None else torch.empty((m, n), device=x.device, dtype=x.dtype)
    out_2d = out_tensor.reshape(-1, n) if out_tensor.shape != (m, n) else out_tensor

    dummy = x2d
    b1_arg = _prepare(b1) if has_bias else dummy
    b2_arg = _prepare(b2) if (has_bias and gated) else dummy
    b3_arg = _prepare(b3) if has_bias else dummy
    w2_arg = w2 if gated else dummy

    grid = (triton.cdiv(m, cfg.BLOCK_M), triton.cdiv(n, cfg.BLOCK_N))
    try:
        fused_mlp_kernel[grid](
            x2d, w1, b1_arg, w2_arg, b2_arg, w3, b3_arg, out_2d,
            m, k, h, n,
            x2d.stride(0), x2d.stride(1),
            w1.stride(0), w1.stride(1),
            (w2.stride(0) if gated else 1), (w2.stride(1) if gated else 1),
            w3.stride(0), w3.stride(1),
            out_2d.stride(0), out_2d.stride(1),
            ACT=ACTIVATION_CODES[activation],
            GATED=gated,
            HAS_BIAS=has_bias,
            IS_FP32=dtype == "float32",
            OUT_DTYPE=DTYPE_CODES[dtype],
            BLOCK_M=cfg.BLOCK_M,
            BLOCK_N=cfg.BLOCK_N,
            BLOCK_H=cfg.BLOCK_H,
            BLOCK_K=cfg.BLOCK_K,
            num_warps=cfg.num_warps,
            num_stages=cfg.num_stages,
        )
    except Exception as exc:
        raise CompilationError(f"fused_mlp kernel failed to compile/run: {exc}") from exc

    return out_2d.reshape(original_shape[:-1] + (n,))


def run_matmul(
    a: torch.Tensor,
    b: torch.Tensor,
    *,
    activation: str | None = None,
    bias: torch.Tensor | None = None,
    config: KernelConfig | dict | None = None,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    require_gpu()
    a = _prepare(a)
    b = _prepare(b)
    if a.ndim < 2 or b.ndim != 2:
        raise ValueError("matmul expects a (..., K) tensor and a 2D (K, N) weight")
    k = a.shape[-1]
    n = b.shape[1]
    if b.shape[0] != k:
        raise ValueError(f"Incompatible shapes a{tuple(a.shape)} b{tuple(b.shape)}")
    if bias is not None:
        if bias.ndim != 1 or bias.shape[0] != n:
            raise ValueError(f"bias must be 1D of length {n}, got {tuple(bias.shape)}")
        bias = _prepare(bias)
    dtype = _validate_dtype(a, b, bias)
    original_shape = a.shape
    a2d = a.reshape(-1, k)
    m = a2d.shape[0]
    cfg = config if isinstance(config, KernelConfig) else KernelConfig(**config) if config else default_config(m, k, n, dtype)
    out_tensor = out if out is not None else torch.empty((m, n), device=a.device, dtype=a.dtype)
    grid = (triton.cdiv(m, cfg.BLOCK_M), triton.cdiv(n, cfg.BLOCK_N))
    try:
        matmul_kernel[grid](
            a2d, b, out_tensor, bias if bias is not None else a2d,
            m, n, k,
            a2d.stride(0), a2d.stride(1),
            b.stride(0), b.stride(1),
            out_tensor.stride(0), out_tensor.stride(1),
            ACT=ACTIVATION_CODES.get(activation or "gelu", 0),
            DO_ACT=activation is not None,
            HAS_BIAS=bias is not None,
            IS_FP32=dtype == "float32",
            OUT_DTYPE=DTYPE_CODES[dtype],
            BLOCK_M=cfg.BLOCK_M,
            BLOCK_N=cfg.BLOCK_N,
            BLOCK_K=cfg.BLOCK_K,
            num_warps=cfg.num_warps,
            num_stages=cfg.num_stages,
        )
    except Exception as exc:
        raise CompilationError(f"matmul kernel failed to compile/run: {exc}") from exc
    return out_tensor.reshape(original_shape[:-1] + (n,))


def run_gated_elementwise(
    gate: torch.Tensor,
    up: torch.Tensor,
    *,
    activation: str = "gelu",
    block: int = 1024,
) -> torch.Tensor:
    require_gpu()
    if gate.shape != up.shape:
        raise ValueError("gate and up must share a shape")
    gate = _prepare(gate)
    up = _prepare(up)
    dtype = _validate_dtype(gate, up)
    out = torch.empty_like(gate)
    n = gate.numel()
    grid = (triton.cdiv(n, block),)
    gated_elementwise_kernel[grid](
        gate, up, out, n,
        ACT=ACTIVATION_CODES[activation],
        OUT_DTYPE=DTYPE_CODES[dtype],
        BLOCK=block,
        num_warps=4,
    )
    return out


def run_activation(x: torch.Tensor, kind: str = "gelu", block: int = 1024) -> torch.Tensor:
    require_gpu()
    x = _prepare(x)
    dtype = _validate_dtype(x)
    out = torch.empty_like(x)
    n = x.numel()
    grid = (triton.cdiv(n, block),)
    activation_kernel[grid](
        x, out, n,
        ACT=ACTIVATION_CODES[kind],
        OUT_DTYPE=DTYPE_CODES[dtype],
        BLOCK=block,
        num_warps=4,
    )
    return out


def run_softmax(x: torch.Tensor, dim: int = -1) -> torch.Tensor:
    require_gpu()
    if dim not in (-1, x.ndim - 1):
        raise ValueError("FABLE's softmax kernel supports the last dimension only")
    x = _prepare(x)
    if x.ndim < 2:
        raise ValueError("softmax expects at least a 2D tensor")
    dtype = _validate_dtype(x)
    n_cols = x.shape[-1]
    rows = x.numel() // n_cols
    x2d = x.reshape(rows, n_cols)
    out = torch.empty_like(x2d)
    block_n = triton.next_power_of_2(n_cols)
    if block_n > 65536:
        raise ValueError("softmax column count exceeds the supported block size")
    softmax_kernel[(rows,)](
        x2d, out, rows, n_cols, x2d.stride(0),
        OUT_DTYPE=DTYPE_CODES[dtype],
        BLOCK_N=block_n,
        num_warps=8 if block_n >= 2048 else 4,
    )
    return out.reshape(x.shape)


def run_layernorm(
    x: torch.Tensor,
    weight: torch.Tensor | None = None,
    bias: torch.Tensor | None = None,
    eps: float = 1e-5,
) -> torch.Tensor:
    require_gpu()
    x = _prepare(x)
    if x.ndim < 2:
        raise ValueError("layer_norm expects at least a 2D tensor")
    dtype = _validate_dtype(x, weight, bias)
    n_cols = x.shape[-1]
    rows = x.numel() // n_cols
    x2d = x.reshape(rows, n_cols)
    out = torch.empty_like(x2d)
    block_n = triton.next_power_of_2(n_cols)
    if block_n > 65536:
        raise ValueError("layer_norm width exceeds the supported block size")
    if (weight is None) != (bias is None):
        raise ValueError("layer_norm requires both weight and bias, or neither (FABLE kernel limitation)")
    affine = weight is not None and bias is not None
    dummy = x2d
    layernorm_kernel[(rows,)](
        x2d,
        _prepare(weight) if affine else dummy,
        _prepare(bias) if affine else dummy,
        out,
        rows, n_cols, x2d.stride(0), eps,
        AFFINE=affine,
        OUT_DTYPE=DTYPE_CODES[dtype],
        BLOCK_N=block_n,
        num_warps=8 if block_n >= 2048 else 4,
    )
    return out.reshape(x.shape)


def kernel_source(kernel_name: str) -> str:
    """Source of a real Triton kernel, for the Kernel Lab UI and exports."""
    table = {
        "fused_mlp": "fused_mlp_kernel",
        "matmul": "matmul_kernel",
        "gated_elementwise": "gated_elementwise_kernel",
        "activation": "activation_kernel",
        "softmax": "softmax_kernel",
        "layernorm": "layernorm_kernel",
    }
    attr = table.get(kernel_name)
    if attr is None:
        raise KeyError(f"Unknown kernel {kernel_name!r}")
    fn = globals().get(attr)
    if fn is None:
        raise BackendUnavailableError("Triton is not available, so kernel sources cannot be inspected.")
    target = getattr(fn, "fn", fn)
    return inspect.getsource(target)


def helper_sources() -> dict[str, str]:
    """Source of shared JIT helpers used by exported kernels."""
    if not TRITON_AVAILABLE:
        raise BackendUnavailableError("Triton is not available.")
    result = {}
    for name in ("_activation", "_cast_out"):
        fn = globals().get(name)
        if fn is not None:
            result[name] = inspect.getsource(getattr(fn, "fn", fn))
    return result


def last_compiled_metadata(kernel_name: str = "fused_mlp") -> dict | None:
    """Return Triton's compilation metadata for the most recent kernel variant.

    Register counts are only reported when Triton exposes them; otherwise the
    caller receives ``None`` instead of a fabricated value.
    """
    if not TRITON_AVAILABLE:
        return None
    attr = {
        "fused_mlp": "fused_mlp_kernel",
        "matmul": "matmul_kernel",
        "gated_elementwise": "gated_elementwise_kernel",
        "activation": "activation_kernel",
        "softmax": "softmax_kernel",
        "layernorm": "layernorm_kernel",
    }.get(kernel_name)
    fn = globals().get(attr) if attr else None
    if fn is None:
        return None
    try:
        caches = getattr(fn, "device_caches", None)
        if caches:
            for entry in caches.values():
                # Triton 3.9 stores (kernel_cache, ... ) tuples; older versions store dicts.
                kernel_cache = entry[0] if isinstance(entry, tuple) else entry
                if not hasattr(kernel_cache, "values"):
                    continue
                compiled_list = list(kernel_cache.values())
                if not compiled_list:
                    continue
                compiled = compiled_list[-1]
                metadata = getattr(compiled, "metadata", None)
                return {
                    "n_regs": getattr(compiled, "n_regs", None),
                    "n_spills": getattr(compiled, "n_spills", None),
                    "shared_memory_bytes": getattr(metadata, "shared", None),
                    "num_warps": getattr(metadata, "num_warps", None),
                    "num_stages": getattr(metadata, "num_stages", None),
                    "name": getattr(metadata, "name", attr),
                }
    except Exception:
        return None
    return None


CPU_REFERENCE_AVAILABLE = True


def cpu_fallback(name: str, *args, **kwargs):
    """Explicit CPU path used only when the caller chooses it and labels it."""
    fns = {
        "fused_mlp": reference.mlp_forward,
        "matmul": reference.matmul,
        "matmul_activation": reference.matmul_activation,
        "gated_elementwise": reference.gelu_mul,
        "activation": reference.activation,
        "softmax": reference.softmax,
        "layernorm": reference.layer_norm,
    }
    fn = fns[name]
    return fn(*args, **kwargs)
