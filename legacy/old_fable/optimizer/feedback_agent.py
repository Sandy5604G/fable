"""
Feedback Agent - Analyzes failures and decides improvement strategy
"""

import torch
from typing import Dict, List, Optional

class FeedbackAgent:
    """
    Analyzes execution trajectory and decides updates
    """
    
    def __init__(self, llm_model=None):
        self.model = llm_model
        self.buffer = []
    
    def analyze_trajectory(self, trajectory: Dict) -> Dict:
        """
        Analyze execution trajectory and identify bottlenecks
        """
        analysis = {
            'bottleneck_type': None,
            'score': 0.0,
            'improvement_suggestion': None,
            'decision': None  # 'harness' or 'weight'
        }
        
        # Extract metrics
        speedup = trajectory.get('speedup', 1.0)
        correctness = trajectory.get('correctness', False)
        runtime = trajectory.get('runtime', 0)
        
        # Analyze
        if not correctness:
            analysis['bottleneck_type'] = 'correctness'
            analysis['score'] = 0.0
            analysis['decision'] = 'harness'
            analysis['improvement_suggestion'] = "Fix correctness issues in kernel"
        elif speedup < 1.5:
            analysis['bottleneck_type'] = 'performance'
            analysis['score'] = speedup / 2.0
            analysis['decision'] = 'weight'
            analysis['improvement_suggestion'] = "Increase block sizes for better performance"
        elif speedup < 2.0:
            analysis['bottleneck_type'] = 'optimization'
            analysis['score'] = speedup / 2.0
            analysis['decision'] = 'harness'
            analysis['improvement_suggestion'] = "Use vectorized loads for better performance"
        else:
            analysis['bottleneck_type'] = 'none'
            analysis['score'] = 1.0
            analysis['decision'] = None
        
        return analysis
    
    def generate_scaffold_update(self, analysis: Dict, current_scaffold: str) -> str:
        """
        Generate improved scaffold based on analysis
        """
        if analysis['bottleneck_type'] == 'correctness':
            return """
# Updated kernel with correctness fixes
@triton.jit
def corrected_kernel(...):
    # Added boundary checks
    # Fixed memory access patterns
    pass
"""
        elif analysis['bottleneck_type'] == 'optimization':
            return """
# Optimized kernel with better tile sizes
@triton.jit
def optimized_kernel(...):
    BLOCK_SIZE_M = 256  # Increased for better occupancy
    BLOCK_SIZE_N = 256
    # Added vectorized loads
    pass
"""
        return current_scaffold
    
    def trigger_rl_update(self, trajectory_buffer: List) -> Dict:
        """
        Trigger reinforcement learning update
        """
        if len(trajectory_buffer) < 10:
            return None
        
        # Aggregate rewards
        rewards = [t.get('speedup', 1.0) * t.get('correctness', False) for t in trajectory_buffer]
        avg_reward = sum(rewards) / len(rewards)
        
        return {
            'action': 'weight_update',
            'avg_reward': avg_reward,
            'num_samples': len(trajectory_buffer)
        }
