"""
Operation Signature Extraction - Maps PyTorch ops to Triton kernels
"""

import torch
import torch.nn.functional as F
from typing import List, Dict, Any

class OpSignatureExtractor:
    """Extracts operation signatures for kernel generation"""
    
    OP_MAPPING = {
        'matmul': {
            'triton_template': 'matmul_kernel',
            'parameters': ['BLOCK_SIZE_M', 'BLOCK_SIZE_N', 'BLOCK_SIZE_K'],
            'defaults': {'BLOCK_SIZE_M': 128, 'BLOCK_SIZE_N': 256, 'BLOCK_SIZE_K': 64}
        },
        'softmax': {
            'triton_template': 'softmax_kernel',
            'parameters': ['BLOCK_SIZE'],
            'defaults': {'BLOCK_SIZE': 1024}
        },
        'gelu': {
            'triton_template': 'gelu_kernel',
            'parameters': ['BLOCK_SIZE'],
            'defaults': {'BLOCK_SIZE': 1024}
        },
        'rms_norm': {
            'triton_template': 'rms_norm_kernel',
            'parameters': ['BLOCK_SIZE'],
            'defaults': {'BLOCK_SIZE': 1024}
        },
        'addmm': {
            'triton_template': 'addmm_kernel',
            'parameters': ['BLOCK_SIZE_M', 'BLOCK_SIZE_N', 'BLOCK_SIZE_K'],
            'defaults': {'BLOCK_SIZE_M': 128, 'BLOCK_SIZE_N': 256, 'BLOCK_SIZE_K': 64}
        }
    }
    
    def extract(self, op_name: str, input_shapes: dict) -> dict:
        """Extract operation signature for kernel generation"""
        if op_name in self.OP_MAPPING:
            return self.OP_MAPPING[op_name]
        return {
            'triton_template': 'generic_kernel',
            'parameters': ['BLOCK_SIZE'],
            'defaults': {'BLOCK_SIZE': 512}
        }
    
    def get_fusion_candidates(self, ops: List[str]) -> List[dict]:
        """Identify operations that can be fused"""
        fusion_patterns = [
            ['matmul', 'gelu'],
            ['matmul', 'rms_norm'],
            ['matmul', 'gelu', 'rms_norm']
        ]
        candidates = []
        for pattern in fusion_patterns:
            pattern_len = len(pattern)
            for i in range(len(ops) - pattern_len + 1):
                if ops[i:i+pattern_len] == pattern:
                    candidates.append({
                        'start': i,
                        'end': i + pattern_len,
                        'pattern': pattern
                    })
        return candidates
