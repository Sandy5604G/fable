"""
Performance Profiling - Runtime measurement in microseconds
"""

import torch
import time

class Profiler:
    """Measure kernel runtime performance"""
    
    @staticmethod
    def measure_runtime(func, input_shape=(1, 1024), num_iterations=100):
        """Measure runtime in microseconds"""
        # Warmup
        for _ in range(10):
            func(torch.randn(input_shape, device='cuda'))
        
        torch.cuda.synchronize()
        
        start = time.perf_counter()
        for _ in range(num_iterations):
            func(torch.randn(input_shape, device='cuda'))
        torch.cuda.synchronize()
        
        total_time = time.perf_counter() - start
        avg_time = (total_time / num_iterations) * 1_000_000  # microseconds
        
        return avg_time
    
    @staticmethod
    def get_speedup(baseline_time, optimized_time):
        """Calculate speedup factor"""
        return baseline_time / optimized_time
