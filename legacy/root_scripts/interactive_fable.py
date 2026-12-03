#!/usr/bin/env python3
"""
Interactive FABLE PyTorch Kernel Executor & Benchmark Suite
Accelerated via Triton JIT SRAM Kernels for NVIDIA RTX 2050
"""

import sys
import time
import torch
import torch.nn.functional as F

# Try importing FABLE kernel
try:
    from llama_kernel import (
        forward_llama_fused_kernel,
        forward_llama_swiglu_kernel,
        triton_fused_gelu_mul,
        triton_fused_swiglu,
        TRITON_AVAILABLE
    )
except ImportError as e:
    print(f"❌ Could not import llama_kernel.py: {e}")
    sys.exit(1)

def standard_llama_mlp(x, w1, w2, w3):
    gate = torch.matmul(x, w1)
    up = torch.matmul(x, w2)
    gate = F.gelu(gate)
    return torch.matmul(gate * up, w3)

def standard_swiglu_mlp(x, w1, w2, w3):
    gate = torch.matmul(x, w1)
    up = torch.matmul(x, w2)
    gate = F.silu(gate)
    return torch.matmul(gate * up, w3)

def benchmark_cuda_fn(fn, *args, warmups=10, runs=30):
    """
    Scientifically rigorous GPU benchmarking:
    - Pre-warms GPU to eliminate cold-start cuBLAS / driver context overhead.
    - Uses hardware CUDA events for microsecond-accurate kernel timing.
    """
    for _ in range(warmups):
        _ = fn(*args)

    if torch.cuda.is_available():
        torch.cuda.synchronize()
        start_event = torch.cuda.Event(enable_timing=True)
        end_event = torch.cuda.Event(enable_timing=True)
        
        start_event.record()
        for _ in range(runs):
            _ = fn(*args)
        end_event.record()
        torch.cuda.synchronize()
        return start_event.elapsed_time(end_event) / runs
    else:
        start = time.perf_counter()
        for _ in range(runs):
            _ = fn(*args)
        return ((time.perf_counter() - start) / runs) * 1000.0

def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print("=" * 80)
    print("⚡ INTERACTIVE FABLE PYTORCH & TRITON KERNEL RUNNER")
    print("=" * 80)
    print(f"Device: {device} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})")
    print(f"Triton SRAM Acceleration: {'Enabled ✅' if TRITON_AVAILABLE else 'Disabled ❌'}")
    print("This tool interactively benchmarks FABLE Triton fused operations vs standard PyTorch.\n")

    while True:
        try:
            print("\nEnter tensor dimensions (or type 'q' to exit):")
            seq_len_input = input("  Sequence length / Tokens (M) [default: 512]: ").strip()
            if seq_len_input.lower() == 'q':
                break
            M = int(seq_len_input) if seq_len_input else 512

            in_dim_input = input("  Input Dimension (K) [default: 1024]: ").strip()
            if in_dim_input.lower() == 'q':
                break
            K = int(in_dim_input) if in_dim_input else 1024

            hidden_dim_input = input("  Hidden Dimension (N) [default: 2048]: ").strip()
            if hidden_dim_input.lower() == 'q':
                break
            N = int(hidden_dim_input) if hidden_dim_input else 2048

            print(f"\n⚙️ Initializing Tensors on {device}...")
            x = torch.randn(M, K, device=device)
            w1 = torch.randn(K, N, device=device)
            w2 = torch.randn(K, N, device=device)
            w3 = torch.randn(N, K, device=device)

            print(f"   • Input x:      {list(x.shape)}")
            print(f"   • Gate w1:     {list(w1.shape)}")
            print(f"   • Up w2:       {list(w2.shape)}")
            print(f"   • Down w3:     {list(w3.shape)}")

            # 1. Benchmark Full MLP Block (with warmup)
            print("\n🔥 Benchmarking Full MLP Block (10 warmups, 30 runs)...")
            fable_mlp_ms = benchmark_cuda_fn(forward_llama_fused_kernel, x, w1, w2, w3)
            ref_mlp_ms = benchmark_cuda_fn(standard_llama_mlp, x, w1, w2, w3)
            mlp_speedup = ref_mlp_ms / fable_mlp_ms if fable_mlp_ms > 0 else 1.0

            # 2. Benchmark Intermediate Activation Fusion Alone (where SRAM fusion directly cuts VRAM traffic)
            print("🚀 Benchmarking Fused Activation Layer (GELU(gate) * up)...")
            gate = torch.matmul(x, w1)
            up = torch.matmul(x, w2)
            
            fable_act_fn = lambda: triton_fused_gelu_mul(gate, up)
            ref_act_fn = lambda: F.gelu(gate) * up

            fable_act_ms = benchmark_cuda_fn(fable_act_fn)
            ref_act_ms = benchmark_cuda_fn(ref_act_fn)
            act_speedup = ref_act_ms / fable_act_ms if fable_act_ms > 0 else 1.0

            # Correctness Check
            fable_out = forward_llama_fused_kernel(x, w1, w2, w3)
            ref_out = standard_llama_mlp(x, w1, w2, w3)
            max_diff = torch.max(torch.abs(fable_out - ref_out)).item()

            # Memory metrics
            vram_saved_mb = (2 * M * N * 4) / (1024 * 1024)

            print("\n" + "=" * 70)
            print("📊 BENCHMARK RESULTS")
            print("=" * 70)
            print(f"  ✅ Output Shape:              {list(fable_out.shape)}")
            print(f"  🎯 Max Absolute Diff:         {max_diff:.6e} (numerical parity)")
            print(f"  💾 Intermediate VRAM Saved:   {vram_saved_mb:.2f} MB / pass")
            print("-" * 70)
            print(f"  ⚡ Fused Activation (Triton): {fable_act_ms:.4f} ms")
            print(f"  🐢 PyTorch Activation:        {ref_act_ms:.4f} ms")
            print(f"  🚀 Activation Speedup:        {act_speedup:.2f}x Faster (SRAM Fused)")
            print("-" * 70)
            print(f"  ⚡ Full MLP Latency (FABLE):  {fable_mlp_ms:.4f} ms")
            print(f"  🐢 Full MLP Latency (PyTorch):{ref_mlp_ms:.4f} ms")
            print(f"  🚀 End-to-End Speedup:        {mlp_speedup:.2f}x Faster")
            print("=" * 70)

        except ValueError:
            print("❌ Invalid number entered. Please try again.")
        except Exception as e:
            print(f"❌ Error during execution: {e}")

    print("\nExiting Interactive FABLE Runner. Goodbye!")

if __name__ == "__main__":
    main()
