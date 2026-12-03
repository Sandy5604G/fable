"""
Prompt Templates - Harness prompts for kernel generation
"""

SYSTEM_PROMPT = """You are an expert GPU kernel engineer. You specialize in writing optimized Triton kernels.
Your task is to generate efficient, correct, and high-performance kernels.

Key optimization principles:
1. Use shared memory tiling to minimize global memory access
2. Use coalesced memory access patterns
3. Use vectorized loads (float4) when possible
4. Minimize warp divergence
5. Use appropriate block sizes for the target hardware

Respond ONLY with the Triton kernel code. No explanations. No other text."""

def get_kernel_generation_prompt(op_sequence: list, shapes: dict, target_gpu: str = "H100") -> str:
    """Generate prompt for kernel generation"""
    ops_str = " → ".join(op_sequence)
    return f"""
Operation Sequence: {ops_str}
Input Shapes: {shapes}
Target GPU: {target_gpu}

Generate a fused Triton kernel that executes all operations in a single kernel launch.
"""

def get_fusion_prompt(op1: str, op2: str) -> str:
    """Prompt for fusing two operations"""
    return f"""
Fuse {op1} and {op2} into a single Triton kernel.

Optimization goals:
1. Reduce global memory read/write
2. Use shared memory for intermediate results
3. Maintain numerical precision
4. Maximize occupancy

Generate the fused Triton kernel code:
"""

def get_improvement_prompt(current_kernel: str, speedup: float, target_speedup: float) -> str:
    """Prompt for improving an existing kernel"""
    return f"""
Current Kernel:
```triton
{current_kernel}
```

Performance: {speedup:.2f}x speedup (target: {target_speedup:.2f}x)

Analyze the bottlenecks and generate an improved kernel that achieves at least {target_speedup:.2f}x speedup.

Generate the improved Triton kernel:
"""
