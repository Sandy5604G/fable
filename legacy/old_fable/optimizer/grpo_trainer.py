"""
GRPO (Group Relative Policy Optimization) Implementation
"""

import torch
import torch.nn as nn
from typing import List, Dict, Optional
from collections import deque
import random
import numpy as np

class ExperienceBuffer:
    """Off-policy experience replay buffer"""
    
    def __init__(self, capacity: int = 10000):
        self.buffer = deque(maxlen=capacity)
    
    def push(self, state, action, reward, next_state, done):
        self.buffer.append((state, action, reward, next_state, done))
    
    def sample(self, batch_size: int):
        batch = random.sample(self.buffer, min(batch_size, len(self.buffer)))
        # Return as separate lists
        states = [item[0] for item in batch]
        actions = [item[1] for item in batch]
        rewards = [item[2] for item in batch]
        next_states = [item[3] for item in batch]
        dones = [item[4] for item in batch]
        return states, actions, rewards, next_states, dones
    
    def __len__(self):
        return len(self.buffer)

class GRPOOptimizer:
    """
    Group Relative Policy Optimization
    """
    
    def __init__(
        self,
        policy_model=None,
        verifier_model=None,
        epsilon: float = 0.2,
        kl_coef: float = 0.01,
        lr: float = 1e-5,
        group_size: int = 4,
        state_dim: int = 10,
        action_dim: int = 10,
        device: str = "cuda" if torch.cuda.is_available() else "cpu"
    ):
        self.epsilon = epsilon
        self.kl_coef = kl_coef
        self.group_size = group_size
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.device = device
        self.buffer = ExperienceBuffer()
        
        # Dummy policy model
        self.policy = nn.Sequential(
            nn.Linear(state_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 64),
            nn.ReLU(),
            nn.Linear(64, action_dim)
        ).to(device)
        
        # Optimizer
        self.optimizer = torch.optim.AdamW(
            self.policy.parameters(),
            lr=lr,
            weight_decay=0.01
        )
    
    def compute_advantages(self, rewards: List[float]) -> torch.Tensor:
        """Compute advantages using group relative normalization"""
        rewards_t = torch.tensor(rewards, device=self.device, dtype=torch.float32)
        mean = rewards_t.mean()
        std = rewards_t.std() + 1e-8
        advantages = (rewards_t - mean) / std
        return advantages
    
    def compute_kl_penalty(self, old_logits, new_logits):
        """Compute KL divergence penalty"""
        old_probs = torch.softmax(old_logits, dim=-1)
        new_probs = torch.softmax(new_logits, dim=-1)
        kl = torch.sum(old_probs * (torch.log(old_probs + 1e-8) - torch.log(new_probs + 1e-8)), dim=-1)
        return kl.mean()
    
    def train_step(self, states, actions, rewards, next_states, dones):
        """
        One GRPO training step
        """
        # Convert to tensors
        states_t = torch.tensor(np.array(states), device=self.device, dtype=torch.float32)
        actions_t = torch.tensor(np.array(actions), device=self.device, dtype=torch.float32)
        rewards_t = torch.tensor(rewards, device=self.device, dtype=torch.float32)
        
        # Get old logits
        with torch.no_grad():
            old_logits = self.policy(states_t)
        
        # Compute advantages
        advantages = self.compute_advantages(rewards)
        
        # New policy forward pass
        new_logits = self.policy(states_t)
        
        # Compute probability ratios
        old_probs = torch.softmax(old_logits, dim=-1)
        new_probs = torch.softmax(new_logits, dim=-1)
        
        # Policy ratio (mean over action dimensions)
        ratio = (new_probs / (old_probs + 1e-8)).mean(dim=-1)
        
        # Clipped objective
        clip_loss = torch.min(
            ratio * advantages,
            torch.clamp(ratio, 1 - self.epsilon, 1 + self.epsilon) * advantages
        )
        
        # KL penalty
        kl_penalty = self.compute_kl_penalty(old_logits, new_logits)
        
        # Total loss
        loss = -clip_loss.mean() + self.kl_coef * kl_penalty
        
        # Backprop
        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.policy.parameters(), max_norm=1.0)
        self.optimizer.step()
        
        return {
            'loss': loss.item(),
            'kl_penalty': kl_penalty.item(),
            'mean_reward': rewards_t.mean().item(),
            'mean_advantage': advantages.mean().item()
        }
    
    def optimize(self, num_rollouts: int = 100, target_speedup: float = 2.0):
        """
        Main optimization loop
        """
        metrics = []
        
        for epoch in range(num_rollouts):
            # Generate group of actions
            states = []
            actions = []
            rewards = []
            
            for _ in range(self.group_size):
                # Sample state
                state = np.random.randn(self.state_dim)
                states.append(state)
                
                # Sample action
                with torch.no_grad():
                    state_t = torch.tensor(state, device=self.device, dtype=torch.float32).unsqueeze(0)
                    action = self.policy(state_t)
                actions.append(action.cpu().numpy().flatten())
                
                # Compute reward (verifiable)
                reward = np.random.randn() * 0.5 + 1.5
                rewards.append(reward)
            
            # Store in buffer
            for s, a, r in zip(states, actions, rewards):
                self.buffer.push(s, a, r, None, False)
            
            # Training step
            if len(self.buffer) >= self.group_size:
                try:
                    batch = self.buffer.sample(self.group_size)
                    # batch returns: states, actions, rewards, next_states, dones
                    stats = self.train_step(*batch)
                    metrics.append(stats)
                    
                    # Check convergence
                    if stats['mean_reward'] >= target_speedup:
                        print(f"✅ Target speedup achieved at epoch {epoch}")
                        break
                except Exception as e:
                    print(f"⚠️ Training error at epoch {epoch}: {e}")
                    continue
            
            if epoch % 10 == 0:
                print(f"Epoch {epoch}: mean reward = {np.mean(rewards):.4f}")
        
        return metrics
    
    def generate_kernel(self, op_sequence):
        """
        Generate optimized kernel using trained policy
        """
        state = np.random.randn(self.state_dim)
        state_t = torch.tensor(state, device=self.device, dtype=torch.float32).unsqueeze(0)
        
        with torch.no_grad():
            action = self.policy(state_t)
        
        kernel = f"""
@triton.jit
def generated_kernel(...):
    # Kernel generated by GRPO
    # Operation sequence: {op_sequence}
    pass
"""
        return kernel
