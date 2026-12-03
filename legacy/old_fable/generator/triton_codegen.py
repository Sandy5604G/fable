"""
Triton Code Generation - Generate Triton kernels from templates
"""

from typing import Dict, List, Optional

class TritonCodeGenerator:
    """Generates Triton kernel code"""
    
    SOFTMAX_TEMPLATE = """
@triton.jit
def softmax_kernel(
    input_ptr, output_ptr,
    M, N,
    BLOCK_SIZE: tl.constexpr
):
    row = tl.program_id(0)
    col_offsets = tl.arange(0, BLOCK_SIZE)
    mask = col_offsets < N
    
    x = tl.load(input_ptr + row * N + col_offsets, mask=mask, other=-float('inf'))
    max_val = tl.max(x, axis=0)
    exp_x = tl.exp(x - max_val)
    sum_exp = tl.sum(exp_x, axis=0)
    y = exp_x / sum_exp
    
    tl.store(output_ptr + row * N + col_offsets, y, mask=mask)
"""
    
    MATMUL_TEMPLATE = """
@triton.jit
def matmul_kernel(
    a_ptr, b_ptr, c_ptr,
    M, N, K,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr
):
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
    
    c_ptrs = c_ptr + pid_m * BLOCK_SIZE_M * N + pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_M)[:, None] * N + tl.arange(0, BLOCK_SIZE_N)[None, :]
    tl.store(c_ptrs, acc)
"""
    
    FUSED_MATMUL_GELU_TEMPLATE = """
@triton.jit
def fused_matmul_gelu_kernel(
    a_ptr, b_ptr, c_ptr,
    M, N, K,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr
):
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
    
    c = 0.5 * acc * (1.0 + tl.tanh(0.7978845608 * (acc + 0.044715 * acc * acc * acc)))
    
    c_ptrs = c_ptr + pid_m * BLOCK_SIZE_M * N + pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_M)[:, None] * N + tl.arange(0, BLOCK_SIZE_N)[None, :]
    tl.store(c_ptrs, c)
"""
    
    @staticmethod
    def generate_kernel(op_sequence: List[str], **params) -> str:
        if op_sequence == ['softmax']:
            return TritonCodeGenerator.SOFTMAX_TEMPLATE
        elif op_sequence == ['matmul']:
            return TritonCodeGenerator.MATMUL_TEMPLATE
        elif op_sequence == ['matmul', 'gelu']:
            return TritonCodeGenerator.FUSED_MATMUL_GELU_TEMPLATE
        else:
            ops_str = "_".join(op_sequence)
            return f"""
@triton.jit
def {ops_str}_kernel(
    input_ptr, output_ptr,
    M, N,
    BLOCK_SIZE: tl.constexpr
):
    pid = tl.program_id(0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < N
    
    x = tl.load(input_ptr + offsets, mask=mask, other=0.0)
    y = x
    
    tl.store(output_ptr + offsets, y, mask=mask)
"""
