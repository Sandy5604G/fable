#!/usr/bin/env python3
"""
Test FABLE Kernels with Real-Time Performance & Speedup Comparison
Accelerated via Triton JIT SRAM Kernels for NVIDIA RTX 2050
"""

import sys
import time
import torch
import torch.nn.functional as F

print("=" * 80)
print("🚀 FABLE + LLM Kernel Performance & Integration Test")
print("=" * 80)

# Check device
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
if torch.cuda.is_available():
    print(f"✅ Running on GPU: {torch.cuda.get_device_name(0)}")
else:
    print("ℹ️ Running on CPU (PyTorch Fallback mode)")

# Load FABLE Kernel
print("\n📥 Loading FABLE fused kernel...")
try:
    from llama_kernel import forward_llama_fused_kernel, triton_fused_gelu_mul, TRITON_AVAILABLE
    print(f"✅ FABLE kernel loaded successfully! (Triton SRAM: {'Enabled' if TRITON_AVAILABLE else 'Disabled'})")
except ImportError as e:
    print(f"❌ Could not load llama_kernel: {e}")
    sys.exit(1)

# Standard PyTorch reference function for comparison
def standard_llama_mlp(x, w1, w2, w3):
    gate = torch.matmul(x, w1)
    up = torch.matmul(x, w2)
    gate = F.gelu(gate)
    return torch.matmul(gate * up, w3)

def run_performance_benchmark():
    print("\n" + "=" * 80)
    print("🧪 REAL-TIME KERNEL PERFORMANCE BENCHMARK")
    print("=" * 80)
    
    configs = [
        {"name": "Small (Seq=256, Hidden=1024)", "M": 256, "N": 1024, "K": 1024},
        {"name": "Medium (Seq=1024, Hidden=2048)", "M": 1024, "N": 2048, "K": 2048},
        {"name": "Large (Seq=2048, Hidden=4096)", "M": 2048, "N": 4096, "K": 4096},
    ]
    
    runs = 30
    warmup = 10
    
    print("\n1️⃣  FUSED ACTIVATION LAYER BENCHMARK (GELU(gate) * up in GPU SRAM):")
    print(f"{'Configuration':<35} | {'PyTorch (ms)':<14} | {'FABLE SRAM (ms)':<16} | {'Speedup':<10}")
    print("-" * 83)

    for cfg in configs:
        M, N = cfg["M"], cfg["N"]
        gate = torch.randn(M, N, device=device)
        up = torch.randn(M, N, device=device)

        # PyTorch reference
        for _ in range(warmup):
            _ = F.gelu(gate) * up
        if device.type == 'cuda':
            torch.cuda.synchronize()
        start = time.perf_counter()
        for _ in range(runs):
            _ = F.gelu(gate) * up
        if device.type == 'cuda':
            torch.cuda.synchronize()
        pt_act_ms = ((time.perf_counter() - start) / runs) * 1000.0

        # FABLE Triton fused
        for _ in range(warmup):
            _ = triton_fused_gelu_mul(gate, up)
        if device.type == 'cuda':
            torch.cuda.synchronize()
        start = time.perf_counter()
        for _ in range(runs):
            _ = triton_fused_gelu_mul(gate, up)
        if device.type == 'cuda':
            torch.cuda.synchronize()
        fable_act_ms = ((time.perf_counter() - start) / runs) * 1000.0

        speedup = pt_act_ms / fable_act_ms if fable_act_ms > 0 else 1.0
        print(f"{cfg['name']:<35} | {pt_act_ms:>12.4f} ms | {fable_act_ms:>14.4f} ms | {speedup:>8.2f}x")

    print("\n2️⃣  END-TO-END MLP FORWARD PASS BENCHMARK (3x MatMul + Fused Activation):")
    print(f"{'Configuration':<35} | {'PyTorch (ms)':<14} | {'FABLE Fused (ms)':<16} | {'Speedup':<10}")
    print("-" * 83)
    
    for cfg in configs:
        M, N, K = cfg["M"], cfg["N"], cfg["K"]
        x = torch.randn(M, K, device=device)
        w1 = torch.randn(K, N, device=device)
        w2 = torch.randn(K, N, device=device)
        w3 = torch.randn(N, N, device=device)
        
        # Warmup Standard PyTorch
        for _ in range(warmup):
            _ = standard_llama_mlp(x, w1, w2, w3)
        if device.type == 'cuda':
            torch.cuda.synchronize()
            
        start = time.perf_counter()
        for _ in range(runs):
            _ = standard_llama_mlp(x, w1, w2, w3)
        if device.type == 'cuda':
            torch.cuda.synchronize()
        standard_ms = ((time.perf_counter() - start) / runs) * 1000.0
        
        # Warmup FABLE Fused Kernel
        for _ in range(warmup):
            _ = forward_llama_fused_kernel(x, w1, w2, w3)
        if device.type == 'cuda':
            torch.cuda.synchronize()
            
        start = time.perf_counter()
        for _ in range(runs):
            _ = forward_llama_fused_kernel(x, w1, w2, w3)
        if device.type == 'cuda':
            torch.cuda.synchronize()
        fable_ms = ((time.perf_counter() - start) / runs) * 1000.0
        
        speedup = standard_ms / fable_ms if fable_ms > 0 else 1.0
        print(f"{cfg['name']:<35} | {standard_ms:>12.4f} ms | {fable_ms:>14.4f} ms | {speedup:>8.2f}x")

def test_correctness():
    print("\n" + "=" * 80)
    print("🧪 CORRECTNESS & ACCURACY VERIFICATION")
    print("=" * 80)
    
    M, N, K = 512, 1024, 1024
    x = torch.randn(M, K, device=device)
    w1 = torch.randn(K, N, device=device)
    w2 = torch.randn(K, N, device=device)
    w3 = torch.randn(N, N, device=device)
    
    gate = torch.matmul(x, w1)
    up = torch.matmul(x, w2)
    act_ref = F.gelu(gate) * up
    act_fable = triton_fused_gelu_mul(gate, up)
    act_diff = torch.max(torch.abs(act_ref - act_fable)).item()

    ref_out = standard_llama_mlp(x, w1, w2, w3)
    fable_out = forward_llama_fused_kernel(x, w1, w2, w3)
    max_diff = torch.max(torch.abs(ref_out - fable_out)).item()
    is_close = torch.allclose(ref_out, fable_out, rtol=1e-3, atol=2e-2)

    print(f"📊 Fused Activation Max Diff:        {act_diff:.6e}")
    print(f"📊 End-to-End MLP Output Max Diff:    {max_diff:.6e}")
    if is_close:
        print("✅ Correctness test PASSED! Kernel matches PyTorch output within floating-point tolerance.")
    else:
        print("⚠️ Warning: Output difference exceeded tolerance threshold.")

if __name__ == "__main__":
    test_correctness()
    run_performance_benchmark()
    
    print("\n" + "=" * 80)
    print("📊 REAL-TIME INTEGRATION SUMMARY")
    print("=" * 80)
    print("✅ FABLE optimized kernel loaded and benchmarked in real-time.")
    print("✅ Ready for vLLM & LLM framework integration.")
    print("=" * 80)
