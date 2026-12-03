"""GRPO (Group Relative Policy Optimization) configuration search.

This is a genuine learning experiment, not a renamed heuristic:

* A categorical policy over kernel-configuration dimensions is trained with
  measured rewards from actual kernel executions.
* For each iteration a *group* of configurations is sampled for the same
  workload state; rewards are normalized *within the group* to produce
  advantages (the defining property of GRPO).
* A PPO-style clipped surrogate with a KL penalty to the reference policy is
  optimized for several epochs on the collected samples.

It is marked experimental: with a small measurement budget the learned policy
is compared against random search under the same budget and the result is
reported honestly.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field

import torch
import torch.nn as nn

DIMENSIONS = ["BLOCK_M", "BLOCK_N", "BLOCK_H", "BLOCK_K", "num_warps", "num_stages"]


def state_vector(dims: dict, dtype: str, gated: bool) -> torch.Tensor:
    def log2(value):
        try:
            return math.log2(max(1, float(value)))
        except Exception:
            return 7.0

    return torch.tensor(
        [
            log2(dims.get("M") or 128) / 13.0,
            log2(dims.get("K") or 128) / 13.0,
            log2(dims.get("H") or 128) / 13.0,
            log2(dims.get("N") or 128) / 13.0,
            1.0 if dtype == "float32" else 0.5 if dtype == "float16" else 0.0,
            1.0 if gated else 0.0,
        ],
        dtype=torch.float32,
    )


class CategoricalPolicy(nn.Module):
    def __init__(self, state_dim: int, choice_counts: list[int], hidden: int = 64):
        super().__init__()
        self.backbone = nn.Sequential(
            nn.Linear(state_dim, hidden),
            nn.Tanh(),
            nn.Linear(hidden, hidden),
            nn.Tanh(),
        )
        self.heads = nn.ModuleList([nn.Linear(hidden, count) for count in choice_counts])

    def forward(self, state: torch.Tensor) -> list[torch.Tensor]:
        features = self.backbone(state)
        return [head(features) for head in self.heads]

    def sample(self, state: torch.Tensor, generator: torch.Generator | None = None):
        logits = self.forward(state)
        indices = []
        log_probs = []
        for logit in logits:
            probs = torch.softmax(logit, dim=-1)
            index = torch.multinomial(probs, 1, generator=generator).item()
            indices.append(index)
            log_probs.append(torch.log(probs[index] + 1e-12))
        return indices, torch.stack(log_probs).sum()

    def log_prob_of(self, state: torch.Tensor, indices: list[int]) -> torch.Tensor:
        logits = self.forward(state)
        total = torch.zeros((), dtype=torch.float32)
        for logit, index in zip(logits, indices):
            total = total + torch.log_softmax(logit, dim=-1)[index]
        return total


@dataclass
class GRPOResult:
    trials: list[dict] = field(default_factory=list)
    best_config: dict | None = None
    best_latency_ms: float | None = None
    iterations: int = 0
    group_size: int = 0
    training_loss: list[float] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    def as_dict(self) -> dict:
        return {
            "trials": self.trials,
            "best_config": self.best_config,
            "best_latency_ms": self.best_latency_ms,
            "iterations": self.iterations,
            "group_size": self.group_size,
            "training_loss": self.training_loss,
            "notes": self.notes,
        }


class GRPOConfigSearch:
    def __init__(
        self,
        values: dict[str, list],
        *,
        iterations: int = 4,
        group_size: int = 4,
        epochs: int = 4,
        clip_epsilon: float = 0.2,
        kl_coef: float = 0.01,
        lr: float = 3e-3,
        seed: int = 0,
        device: str = "cpu",
    ):
        self.values = values
        self.iterations = iterations
        self.group_size = group_size
        self.epochs = epochs
        self.clip_epsilon = clip_epsilon
        self.kl_coef = kl_coef
        self.lr = lr
        self.seed = seed
        self.device = torch.device(device)

        torch.manual_seed(seed)
        random.seed(seed)
        self.choice_counts = [len(values[name]) for name in DIMENSIONS]
        self.policy = CategoricalPolicy(6, self.choice_counts).to(self.device)
        self.reference = CategoricalPolicy(6, self.choice_counts).to(self.device)
        self.reference.load_state_dict(self.policy.state_dict())
        self.reference.eval()
        for param in self.reference.parameters():
            param.requires_grad_(False)
        self.optimizer = torch.optim.AdamW(self.policy.parameters(), lr=lr)

    def _to_config(self, indices: list[int]) -> dict:
        return {name: int(self.values[name][index]) for name, index in zip(DIMENSIONS, indices)}

    def _config_key(self, config: dict) -> tuple:
        return tuple(config[name] for name in DIMENSIONS)

    def run(self, evaluate, dims: dict, dtype: str, gated: bool, budget: int) -> GRPOResult:
        """Train on measured rewards. ``evaluate(config)`` returns a trial dict."""
        state = state_vector(dims, dtype, gated).to(self.device)
        result = GRPOResult(iterations=0, group_size=self.group_size)
        seen: set[tuple] = set()
        generator = torch.Generator(device=self.device)
        generator.manual_seed(self.seed)

        for iteration in range(self.iterations):
            if len(result.trials) >= budget:
                break
            batch = []
            attempts = 0
            while len(batch) < self.group_size and attempts < self.group_size * 8 and len(result.trials) < budget:
                attempts += 1
                indices, log_prob = self.policy.sample(state, generator)
                config = self._to_config(indices)
                key = self._config_key(config)
                if key in seen:
                    continue
                seen.add(key)
                trial = evaluate(config)
                trial["config"] = config
                trial["iteration"] = iteration
                trial["sampled_log_prob"] = float(log_prob.detach().cpu())
                result.trials.append(trial)
                batch.append((indices, log_prob.detach(), trial))

            valid = [item for item in batch if item[2].get("ok") and item[2].get("latency_ms")]
            if not valid:
                result.notes.append(f"Iteration {iteration}: no valid configuration in the group; policy not updated.")
                continue

            rewards = torch.tensor(
                [
                    1.0 / max(1e-9, item[2]["latency_ms"]) if item[2].get("ok") else 0.0
                    for item in batch
                ],
                dtype=torch.float32,
            )
            mean = rewards.mean()
            std = rewards.std(unbiased=False)
            if float(std) < 1e-12:
                result.notes.append(f"Iteration {iteration}: zero reward variance within the group; policy not updated.")
                continue

            advantages = (rewards - mean) / (std + 1e-8)
            old_log_probs = [item[1] for item in batch]
            losses = []
            for _ in range(self.epochs):
                self.optimizer.zero_grad()
                loss = torch.zeros((), dtype=torch.float32, device=self.device)
                for (indices, _, _), advantage, old_log_prob in zip(batch, advantages.tolist(), old_log_probs):
                    new_log_prob = self.policy.log_prob_of(state, indices)
                    ratio = torch.exp(new_log_prob - old_log_prob)
                    clipped = torch.clamp(ratio, 1.0 - self.clip_epsilon, 1.0 + self.clip_epsilon)
                    surrogate = torch.min(ratio * advantage, clipped * advantage)
                    with torch.no_grad():
                        ref_log_prob = self.reference.log_prob_of(state, indices)
                    kl = new_log_prob - ref_log_prob
                    loss = loss - surrogate + self.kl_coef * kl
                loss = loss / max(1, len(batch))
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.policy.parameters(), 1.0)
                self.optimizer.step()
                losses.append(float(loss.detach().cpu()))
            result.training_loss.append(sum(losses) / len(losses))
            result.iterations += 1

        valid_trials = [t for t in result.trials if t.get("ok") and t.get("latency_ms")]
        if valid_trials:
            best = min(valid_trials, key=lambda t: t["latency_ms"])
            result.best_config = best["config"]
            result.best_latency_ms = best["latency_ms"]
        result.notes.append(
            "GRPO search trains a categorical policy on measured latency rewards. "
            "Rewards are hardware-dependent and the experiment is budget-limited; compare with random search."
        )
        return result
