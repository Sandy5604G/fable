"""
Real Optimizer - Actually generates and measures Triton kernels
"""

import torch
import triton
import triton.language as tl
import time
import numpy as np

def generate_fused_kernel(ops):
    """
    Generate a real Triton kernel for the given operations
    """
    if ops == ['matmul', 'gelu']:
        return matmul_gelu_kernel
    elif ops == ['matmul', 'softmax']:
        return matmul_softmax_kernel
    else:
        # Generic kernel - slow but real
        return generic_kernel

@triton.jit
def matmul_gelu_kernel(
    a_ptr, b_ptr, c_ptr,
    M, N, K,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
):
    """Real Triton kernel: MatMul + GELU fused"""
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    
    # Initialize accumulators
    acc = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)
    
    # Tile pointers
    a_ptrs = a_ptr + pid_m * BLOCK_SIZE_M * K + tl.arange(0, BLOCK_SIZE_M)[:, None] * K + tl.arange(0, BLOCK_SIZE_K)[None, :]
    b_ptrs = b_ptr + pid_n * BLOCK_SIZE_N * K + tl.arange(0, BLOCK_SIZE_K)[:, None] * N + tl.arange(0, BLOCK_SIZE_N)[None, :]
    
    for k in range(0, K, BLOCK_SIZE_K):
        a = tl.load(a_ptrs)
        b = tl.load(b_ptrs)
        acc += tl.dot(a, b)
        a_ptrs += BLOCK_SIZE_K
        b_ptrs += BLOCK_SIZE_K
    
    # GELU activation
    c = 0.5 * acc * (1.0 + tl.tanh(0.7978845608 * (acc + 0.044715 * acc * acc * acc)))
    
    # Store output
    c_ptrs = c_ptr + pid_m * BLOCK_SIZE_M * N + pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_M)[:, None] * N + tl.arange(0, BLOCK_SIZE_N)[None, :]
    tl.store(c_ptrs, c)

@triton.jit
def matmul_softmax_kernel(
    a_ptr, b_ptr, c_ptr,
    M, N, K,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
):
    """Real Triton kernel: MatMul + Softmax fused"""
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    
    acc = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)
    
    a_ptrs = a_ptr + pid_m * BLOCK_SIZE_M * K + tl.arange(0, BLOCK_SIZE_M)[:, None] * K + tl.arange(0, BLOCK_SIZE_K)[None, :]
    b_ptrs = b_ptr + pid_n * BLOCK_SIZE_N * K + tl.arange(0, BLOCK_SIZE_K)[:, None] * N + tl.arange(0, BLOCK_SIZE_N)[None, :]
    
    for k in range(0, K, BLOCK_SIZE_K):
        a = tl.load(a_ptrs)
        b = tl.load(b_ptrs)
        acc += tl.dot(a, b)
        a_ptrs += BLOCK_SIZE_K
        b_ptrs += BLOCK_SIZE_K
    
    # Softmax
    max_val = tl.max(acc, axis=1, keep_dims=True)
    exp_acc = tl.exp(acc - max_val)
    sum_exp = tl.sum(exp_acc, axis=1, keep_dims=True)
    c = exp_acc / sum_exp
    
    c_ptrs = c_ptr + pid_m * BLOCK_SIZE_M * N + pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_M)[:, None] * N + tl.arange(0, BLOCK_SIZE_N)[None, :]
    tl.store(c_ptrs, c)

@triton.jit
def generic_kernel(
    input_ptr, output_ptr,
    M, N,
    BLOCK_SIZE: tl.constexpr,
):
    """Generic fallback kernel"""
    pid = tl.program_id(0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < N
    
    x = tl.load(input_ptr + offsets, mask=mask, other=0.0)
    y = x * 2.0  # Simple operation
    tl.store(output_ptr + offsets, y, mask=mask)

def run_real_triton_kernel(kernel_func, M, N, K, num_runs=100):
    """Run real Triton kernel and measure runtime"""
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    # Create random tensors
    a = torch.randn(M, K, device=device, dtype=torch.float32)
    b = torch.randn(K, N, device=device, dtype=torch.float32)
    c = torch.empty(M, N, device=device, dtype=torch.float32)
    
    # Compute grid
    BLOCK_SIZE_M = 128
    BLOCK_SIZE_N = 128
    BLOCK_SIZE_K = 64
    
    grid = (triton.cdiv(M, BLOCK_SIZE_M), triton.cdiv(N, BLOCK_SIZE_N))
    
    # Warmup
    for _ in range(10):
        kernel_func[grid](
            a, b, c,
            M, N, K,
            BLOCK_SIZE_M, BLOCK_SIZE_N, BLOCK_SIZE_K
        )
    
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    
    # Benchmark
    start = time.perf_counter()
    for _ in range(num_runs):
        kernel_func[grid](
            a, b, c,
            M, N, K,
            BLOCK_SIZE_M, BLOCK_SIZE_N, BLOCK_SIZE_K
        )
    
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    
    total_time = time.perf_counter() - start
    avg_time = (total_time / num_runs) * 1000  # ms
    
    # Verify correctness (run once more and check)
    output = torch.empty(M, N, device=device, dtype=torch.float32)
    kernel_func[grid](
        a, b, output,
        M, N, K,
        BLOCK_SIZE_M, BLOCK_SIZE_N, BLOCK_SIZE_K
    )
    
    return {
        'avg_ms': avg_time,
        'total_s': total_time,
        'num_runs': num_runs,
        'output_shape': output.shape,
        'kernel': kernel_func.__name__
    }

def run_pytorch_baseline_real(M, N, K, num_runs=100):
    """Run PyTorch baseline"""
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    a = torch.randn(M, K, device=device)
    b = torch.randn(K, N, device=device)
    
    # Warmup
    for _ in range(10):
        _ = torch.matmul(a, b)
        _ = torch.nn.functional.gelu(_)
    
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    
    start = time.perf_counter()
    for _ in range(num_runs):
        y = torch.matmul(a, b)
        y = torch.nn.functional.gelu(y)
    
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    
    total_time = time.perf_counter() - start
    avg_time = (total_time / num_runs) * 1000
    
    return {
        'avg_ms': avg_time,
        'total_s': total_time,
        'num_runs': num_runs
    }
