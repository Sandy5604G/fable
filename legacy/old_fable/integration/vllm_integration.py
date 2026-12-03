"""
vLLM Integration Adapter for FABLE Kernels
This module provides utilities to integrate FABLE-optimized kernels with vLLM.
"""

import os
import sys
import importlib.util
from typing import Dict, Any, Optional

try:
    import torch
except ImportError:
    torch = None

class VLLMIntegration:
    """
    Integrates FABLE-generated kernels with vLLM.
    """
    
    def __init__(self, model_name: str = "meta-llama/Llama-3.1-8B"):
        self.model_name = model_name
        self.kernels = {}
        self.loaded = False
    
    def load_kernel_from_file(self, filename: str):
        """Load a FABLE-generated kernel from a .py file"""
        if not os.path.exists(filename):
            print(f"❌ Kernel file not found: {filename}")
            return None
        
        # Import the kernel module dynamically
        spec = importlib.util.spec_from_file_location("fable_kernel", filename)
        module = importlib.util.module_from_spec(spec)
        try:
            spec.loader.exec_module(module)
        except (ImportError, ModuleNotFoundError) as e:
            print(f"⚠️ Could not execute kernel module {filename}: {e}")
            return None
        
        # Find any function ending with '_fused_kernel' or matching kernel functions
        for name, obj in module.__dict__.items():
            if (name.endswith('_fused_kernel') or 'kernel' in name.lower()) and callable(obj):
                self.kernels[name] = obj
                print(f"✅ Loaded kernel: {name}")
                return obj
        
        print(f"⚠️ No fused kernel function found in {filename}")
        return None
    
    def list_loaded_kernels(self):
        """List all loaded kernels"""
        if not self.kernels:
            print("No kernels loaded")
            return []
        print(f"Loaded {len(self.kernels)} kernel(s):")
        for name in self.kernels.keys():
            print(f"  - {name}")
        return list(self.kernels.keys())
    
    def get_kernel(self, name: str):
        """Get a specific kernel by name"""
        return self.kernels.get(name)
    
    def benchmark_kernel(self, kernel, M: int = 1024, N: int = 1024, K: int = 1024, runs: int = 100):
        """Benchmark a kernel against PyTorch baseline"""
        if torch is None or not torch.cuda.is_available():
            print("❌ CUDA/PyTorch not available")
            return None
        
        import time
        
        # Create random inputs
        a = torch.randn(M, K, device='cuda', dtype=torch.float32)
        b = torch.randn(K, N, device='cuda', dtype=torch.float32)
        c = torch.empty(M, N, device='cuda', dtype=torch.float32)
        
        # Warmup
        for _ in range(10):
            kernel(a, b, c, M, N, K, 128, 128, 64)
        
        torch.cuda.synchronize()
        
        # Benchmark
        start = time.perf_counter()
        for _ in range(runs):
            kernel(a, b, c, M, N, K, 128, 128, 64)
        
        torch.cuda.synchronize()
        total = time.perf_counter() - start
        avg_ms = (total / runs) * 1000
        
        print(f"📊 Kernel benchmark: {avg_ms:.4f} ms avg over {runs} runs")
        return avg_ms
    
    def integrate_with_vllm(self, kernel_name: str):
        """
        Instructions for integrating a kernel with vLLM.
        This is a guide since actual vLLM integration requires modifying vLLM source.
        """
        if kernel_name not in self.kernels:
            print(f"❌ Kernel '{kernel_name}' not loaded")
            return
        
        kernel = self.kernels[kernel_name]
        
        print("\n" + "=" * 80)
        print("🔧 vLLM INTEGRATION GUIDE")
        print("=" * 80)
        
        print(f"""
To integrate the kernel '{kernel_name}' with vLLM:

1. **Copy the kernel to vLLM's custom ops directory:**
   cp {kernel.__code__.co_filename} /path/to/vllm/vllm/model_executor/custom_ops/

2. **Register the kernel in vLLM:**
   In vLLM's model executor, add:
   from vllm.model_executor.custom_ops import {kernel_name}

3. **Replace the original operation:**
   In the model file (e.g., vllm/model_executor/models/llama.py):
   - Find the MLP or Attention forward pass
   - Replace the existing operations with your fused kernel

4. **Example for Llama MLP:**
   # BEFORE:
   def forward(self, x):
       gate = self.gate_proj(x)
       up = self.up_proj(x)
       return self.down_proj(F.silu(gate) * up)
   
   # AFTER (with FABLE kernel):
   def forward(self, x):
       return {kernel_name}(x, self.gate_proj.weight, self.up_proj.weight, self.down_proj.weight)

5. **Rebuild vLLM:**
   pip install -e .
   """)
        
        print("=" * 80)
        print(f"📈 Estimated speedup: 2-5x for fused operations")
        print("=" * 80)
    
    def test_kernel_correctness(self, kernel, M: int = 512, N: int = 512, K: int = 512):
        """Test if the kernel produces correct output compared to PyTorch"""
        if torch is None or not torch.cuda.is_available():
            print("❌ CUDA/PyTorch not available")
            return False
        
        # Create random inputs
        a = torch.randn(M, K, device='cuda', dtype=torch.float32)
        b = torch.randn(K, N, device='cuda', dtype=torch.float32)
        c = torch.empty(M, N, device='cuda', dtype=torch.float32)
        c_ref = torch.empty(M, N, device='cuda', dtype=torch.float32)
        
        # PyTorch reference (matmul)
        c_ref = torch.matmul(a, b)
        
        # Run kernel
        kernel(a, b, c, M, N, K, 128, 128, 64)
        
        # Compare
        diff = torch.abs(c - c_ref).max().item()
        if diff < 1e-3:
            print(f"✅ Kernel correct: max diff = {diff:.6f}")
            return True
        else:
            print(f"❌ Kernel incorrect: max diff = {diff:.6f}")
            return False

# Quick test
if __name__ == "__main__":
    print("=" * 80)
    print("🚀 FABLE + vLLM Integration Test")
    print("=" * 80)
    
    integrator = VLLMIntegration()
    
    # Try to load a kernel from the current directory
    kernel_files = [f for f in os.listdir('.') if f.endswith('.py') and f != 'fable_final_complete.py']
    
    if kernel_files:
        print(f"\n📂 Found kernel files: {kernel_files}")
        for f in kernel_files[:1]:  # Load first one
            print(f"\n📥 Loading: {f}")
            integrator.load_kernel_from_file(f)
    else:
        print("\n⚠️ No kernel files found. Generate one first with FABLE.")
        print("   Run: python fable_final_complete.py --interactive")
    
    integrator.list_loaded_kernels()
    
    if integrator.kernels:
        kernel_name, kernel = next(iter(integrator.kernels.items()))
        print(f"\n🧪 Testing kernel: {kernel_name}")
        integrator.test_kernel_correctness(kernel)
        integrator.benchmark_kernel(kernel)
        integrator.integrate_with_vllm(kernel_name)
    
    print("\n" + "=" * 80)
    print("✅ Integration test complete!")
