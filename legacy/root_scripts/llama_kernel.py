"""
FABLE Generated Fused Kernels for LLM MLP Execution
Accelerated via Triton JIT SRAM Kernels for NVIDIA RTX 2050 / Ampere GPUs
"""

import os
import sys

# Configure Triton environment for Linux / NTFS paths to prevent shell parsing bugs
os.environ.setdefault("TRITON_PTXAS_PATH", "/home/sandeep/.local/bin/ptxas")
os.environ.setdefault("TRITON_CACHE_DIR", os.path.expanduser("~/.triton/cache"))
os.environ.setdefault("TMPDIR", "/tmp")

try:
    import torch
    import torch.nn.functional as F
except ImportError:
    torch = None
    F = None

try:
    import triton
    import triton.language as tl
    TRITON_AVAILABLE = True
except ImportError:
    triton = None
    tl = None
    TRITON_AVAILABLE = False


if TRITON_AVAILABLE:
    @triton.jit
    def _fused_gelu_mul_kernel(
        gate_ptr, up_ptr, out_ptr,
        n_elements,
        BLOCK_SIZE: tl.constexpr
    ):
        """
        Fuses GELU(gate) * up into a single SRAM kernel pass.
        Eliminates intermediate VRAM roundtrips.
        """
        pid = tl.program_id(axis=0)
        offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        mask = offsets < n_elements

        g = tl.load(gate_ptr + offsets, mask=mask, other=0.0)
        u = tl.load(up_ptr + offsets, mask=mask, other=0.0)

        # Standard PyTorch GELU: 0.5 * x * (1 + erf(x / sqrt(2)))
        erf_g = tl.math.erf(g * 0.7071067811865475)
        gelu_g = 0.5 * g * (1.0 + erf_g)

        out = gelu_g * u
        tl.store(out_ptr + offsets, out, mask=mask)

    @triton.jit
    def _fused_swiglu_kernel(
        gate_ptr, up_ptr, out_ptr,
        n_elements,
        BLOCK_SIZE: tl.constexpr
    ):
        """
        Fuses SiLU(gate) * up (SwiGLU) into a single SRAM kernel pass.
        Eliminates intermediate VRAM roundtrips.
        """
        pid = tl.program_id(axis=0)
        offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        mask = offsets < n_elements

        g = tl.load(gate_ptr + offsets, mask=mask, other=0.0)
        u = tl.load(up_ptr + offsets, mask=mask, other=0.0)

        # SwiGLU: SiLU(g) * u = g * sigmoid(g) * u
        silu_g = g * tl.sigmoid(g)
        out = silu_g * u
        tl.store(out_ptr + offsets, out, mask=mask)

    def triton_fused_gelu_mul(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
        """Executes Triton fused GELU * UP kernel."""
        out = torch.empty_like(gate)
        n_elements = gate.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _fused_gelu_mul_kernel[grid](gate, up, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out

    def triton_fused_swiglu(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
        """Executes Triton fused SwiGLU (SiLU * UP) kernel."""
        out = torch.empty_like(gate)
        n_elements = gate.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _fused_swiglu_kernel[grid](gate, up, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out


def forward_llama_fused_kernel(x: torch.Tensor, w1: torch.Tensor, w2: torch.Tensor, w3: torch.Tensor) -> torch.Tensor:
    """
    FABLE Fused Llama MLP Kernel with Triton JIT activation fusion.
    Computes: (GELU(x @ w1) * (x @ w2)) @ w3 with intermediate SRAM fusion.
    """
    if torch is None:
        raise RuntimeError("PyTorch is required to run forward_llama_fused_kernel")

    gate = torch.matmul(x, w1)
    up = torch.matmul(x, w2)

    if x.is_cuda and TRITON_AVAILABLE:
        intermediate = triton_fused_gelu_mul(gate, up)
    else:
        intermediate = F.gelu(gate) * up

    output = torch.matmul(intermediate, w3)
    return output


def forward_llama_swiglu_kernel(x: torch.Tensor, w1: torch.Tensor, w2: torch.Tensor, w3: torch.Tensor) -> torch.Tensor:
    """
    FABLE Fused Llama SwiGLU Kernel (Llama 3 / Mistral / Qwen standard).
    Computes: (SiLU(x @ w1) * (x @ w2)) @ w3 with intermediate SRAM fusion.
    """
    if torch is None:
        raise RuntimeError("PyTorch is required to run forward_llama_swiglu_kernel")

    gate = torch.matmul(x, w1)
    up = torch.matmul(x, w2)

    if x.is_cuda and TRITON_AVAILABLE:
        intermediate = triton_fused_swiglu(gate, up)
    else:
        intermediate = F.silu(gate) * up

    output = torch.matmul(intermediate, w3)
    return output


# Warmup and JIT compile kernels at import time to prevent cold-start latency spikes
if torch is not None and torch.cuda.is_available() and TRITON_AVAILABLE:
    try:
        _dummy_g = torch.zeros(64, device="cuda", dtype=torch.float32)
        _dummy_u = torch.zeros(64, device="cuda", dtype=torch.float32)
        _ = triton_fused_gelu_mul(_dummy_g, _dummy_u)
        _ = triton_fused_swiglu(_dummy_g, _dummy_u)
        torch.cuda.synchronize()
    except Exception:
        pass


if __name__ == "__main__":
    print("⚡ FABLE Llama Fused Kernel Module Loaded (Triton JIT Enabled)")
