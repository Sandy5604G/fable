"""Autotuning engine.

Correctness gates every candidate: invalid outputs are rejected before timing.
Selection uses measured median latency, never estimated numbers. Results are
cached per (kernel, shape, dtype, activation, GPU).
"""

from __future__ import annotations

import math
import random
import time
from dataclasses import dataclass, field

from fable.benchmark.harness import measure
from fable.compiler.patterns import FusionCandidate
from fable.config import settings
from fable.core.errors import FableError
from fable.optimizer import cache
from fable.optimizer.grpo import GRPOConfigSearch
from fable.optimizer.search_space import build_candidates

STRATEGIES = ["grid", "random", "bayes", "evolutionary", "grpo"]


@dataclass
class AutotuneResult:
    kernel: str
    strategy: str
    trials: list[dict] = field(default_factory=list)
    best_config: dict | None = None
    best_latency_ms: float | None = None
    baseline_latency_ms: float | None = None
    space: dict = field(default_factory=dict)
    cached: bool = False
    notes: list[str] = field(default_factory=list)
    training: dict | None = None
    elapsed_s: float = 0.0

    @property
    def speedup(self) -> float | None:
        if self.best_latency_ms and self.baseline_latency_ms and self.best_latency_ms > 0:
            return self.baseline_latency_ms / self.best_latency_ms
        return None

    def as_dict(self) -> dict:
        valid = [t for t in self.trials if t.get("ok")]
        return {
            "kernel": self.kernel,
            "strategy": self.strategy,
            "best_config": self.best_config,
            "best_latency_ms": self.best_latency_ms,
            "baseline_latency_ms": self.baseline_latency_ms,
            "speedup": self.speedup,
            "space": self.space,
            "cached": self.cached,
            "notes": self.notes,
            "training": self.training,
            "elapsed_s": self.elapsed_s,
            "trials": self.trials,
            "summary": {
                "trials": len(self.trials),
                "valid": len(valid),
                "invalid": len(self.trials) - len(valid),
                "best_latency_ms": self.best_latency_ms,
            },
        }


def evaluator_for_executor(executor, reference_output, *, warmup: int = 5, reps: int = 20):
    """Build a correctness-gated evaluator around a CandidateExecutor."""
    from fable.correctness.metrics import compare_tensors

    def evaluate(config: dict) -> dict:
        try:
            output = executor.forward(config=config)
            if executor.device.startswith("cuda"):
                import torch

                torch.cuda.synchronize()
            metrics = compare_tensors(reference_output, output)
            if not metrics["allclose"]:
                return {
                    "ok": False,
                    "latency_ms": None,
                    "correctness": metrics,
                    "error": f"Numerical mismatch: max_abs={metrics['max_abs_error']:.3e}",
                }
            result = measure(
                lambda: executor.forward(config=config),
                label="autotune",
                device=executor.device,
                warmup=warmup,
                reps=reps,
            )
            return {
                "ok": True,
                "latency_ms": result.median_ms,
                "p95_ms": result.stats.get("p95_ms"),
                "correctness": metrics,
                "error": None,
            }
        except Exception as exc:
            return {"ok": False, "latency_ms": None, "correctness": None, "error": str(exc)}

    return evaluate


class Autotuner:
    def __init__(
        self,
        evaluate,
        candidate: FusionCandidate,
        *,
        strategy: str = "grid",
        max_candidates: int | None = None,
        baseline_latency_ms: float | None = None,
        use_cache: bool = True,
        seed: int = 0,
    ):
        if strategy not in STRATEGIES:
            raise ValueError(f"Unknown strategy {strategy!r}; supported: {STRATEGIES}")
        self.evaluate = evaluate
        self.candidate = candidate
        self.strategy = strategy
        self.max_candidates = max_candidates or settings.autotune_max_candidates
        self.baseline_latency_ms = baseline_latency_ms
        self.use_cache = use_cache
        self.seed = seed
        self.key = cache.make_key(
            candidate.kernel or "unknown",
            candidate.dims,
            candidate.dtype,
            candidate.activation,
            candidate.gated,
        )

    def run(self) -> AutotuneResult:
        start = time.perf_counter()
        if self.use_cache:
            cached = cache.lookup(self.key)
            if cached and cached.get("config"):
                result = AutotuneResult(
                    kernel=self.candidate.kernel or "unknown",
                    strategy=self.strategy,
                    best_config=cached["config"],
                    best_latency_ms=cached.get("latency_ms"),
                    baseline_latency_ms=self.baseline_latency_ms,
                    cached=True,
                    notes=[f"Reused cached configuration measured on {cached.get('gpu', 'this device')}."],
                    space=cached.get("space") or {},
                )
                result.elapsed_s = time.perf_counter() - start
                return result

        candidates, space = build_candidates(self.candidate, max_candidates=max(16, self.max_candidates * 4))
        budget = min(self.max_candidates, len(candidates))
        notes: list[str] = []
        trials: list[dict] = []
        training = None

        if self.strategy == "grid":
            chosen = _diverse(candidates, budget)
            notes.append(f"Grid search over {space['feasible_combinations']} feasible configurations; evaluated {len(chosen)}.")
            for config in chosen:
                trials.append(self._trial(config))
        elif self.strategy == "random":
            rng = random.Random(self.seed)
            chosen = rng.sample(candidates, min(budget, len(candidates)))
            notes.append(f"Random search with seed {self.seed}; evaluated {len(chosen)} of {space['feasible_combinations']} feasible configurations.")
            for config in chosen:
                trials.append(self._trial(config))
        elif self.strategy == "bayes":
            chosen = candidates[:2]
            rng = random.Random(self.seed)
            pool = [c for c in candidates if c not in chosen]
            notes.append("Bayesian optimisation with a Gaussian-process surrogate and expected-improvement acquisition.")
            for config in chosen:
                trials.append(self._trial(config))
            while len(trials) < budget and pool:
                observed = [(t["config"], t["latency_ms"]) for t in trials if t.get("ok")]
                if len(observed) < 2:
                    config = pool.pop(rng.randrange(len(pool)))
                else:
                    index = _expected_improvement_index(observed, pool)
                    config = pool.pop(index)
                trials.append(self._trial(config))
        elif self.strategy == "evolutionary":
            rng = random.Random(self.seed)
            population = rng.sample(candidates, min(max(4, budget // 3), len(candidates)))
            notes.append("Evolutionary search: mutation and selection on measured latency.")
            for config in population:
                trials.append(self._trial(config))
            while len(trials) < budget:
                valid = sorted([t for t in trials if t.get("ok")], key=lambda t: t["latency_ms"])
                if not valid:
                    break
                parent = valid[rng.randrange(min(3, len(valid)))]["config"]
                child = _mutate(parent, space["values"], rng)
                if any(child == t["config"] for t in trials):
                    continue
                trials.append(self._trial(child))
        elif self.strategy == "grpo":
            search = GRPOConfigSearch(
                space["values"],
                iterations=max(2, budget // 4),
                group_size=min(4, max(2, budget // 4)),
                seed=self.seed,
            )
            outcome = search.run(
                lambda config: self.evaluate(config),
                self.candidate.dims,
                self.candidate.dtype,
                self.candidate.gated,
                budget,
            )
            trials = outcome.trials
            training = outcome.as_dict()
            notes.append(
                "GRPO configuration search: measured rewards, group-relative advantages, clipped policy updates. "
                "Experimental and budget-limited; not equivalent to exhaustive tuning."
            )

        valid = [t for t in trials if t.get("ok")]
        result = AutotuneResult(
            kernel=self.candidate.kernel or "unknown",
            strategy=self.strategy,
            trials=trials,
            space=space,
            baseline_latency_ms=self.baseline_latency_ms,
            notes=notes,
            training=training,
        )
        if valid:
            best = min(valid, key=lambda t: t["latency_ms"])
            result.best_config = best["config"]
            result.best_latency_ms = best["latency_ms"]
            cache.store(
                self.key,
                {
                    "config": best["config"],
                    "latency_ms": best["latency_ms"],
                    "strategy": self.strategy,
                    "dims": self.candidate.dims,
                    "dtype": self.candidate.dtype,
                    "activation": self.candidate.activation,
                    "gated": self.candidate.gated,
                    "gpu": _gpu_name(),
                    "space": space,
                },
            )
        else:
            notes.append("No candidate configuration produced a correct result; nothing was cached.")
        result.elapsed_s = time.perf_counter() - start
        return result

    def _trial(self, config: dict) -> dict:
        outcome = self.evaluate(config)
        entry = {
            "config": config,
            "ok": bool(outcome.get("ok")),
            "latency_ms": outcome.get("latency_ms"),
            "error": outcome.get("error"),
            "correctness": outcome.get("correctness"),
        }
        return entry


def _diverse(candidates: list[dict], budget: int) -> list[dict]:
    """Spread a small grid budget over distinct tile shapes before repeats."""
    chosen: list[dict] = []
    seen: set[tuple] = set()
    for config in candidates:
        shape = (config["BLOCK_M"], config["BLOCK_N"], config["BLOCK_H"])
        if shape in seen:
            continue
        seen.add(shape)
        chosen.append(config)
        if len(chosen) >= budget:
            return chosen
    for config in candidates:
        if len(chosen) >= budget:
            break
        if config not in chosen:
            chosen.append(config)
    return chosen


def _gpu_name() -> str:
    try:
        from fable.core.device import get_gpu_info

        return get_gpu_info().name or "cpu"
    except Exception:
        return "unknown"


def _encode(config: dict) -> list[float]:
    return [
        math.log2(config["BLOCK_M"]),
        math.log2(config["BLOCK_N"]),
        math.log2(config["BLOCK_H"]),
        math.log2(config["BLOCK_K"]),
        config["num_warps"] / 8.0,
        config["num_stages"] / 4.0,
    ]


def _expected_improvement_index(observed: list[tuple[dict, float]], pool: list[dict]) -> int:
    """Pick the pool index with the highest expected improvement (Gaussian process)."""
    import numpy as np

    xs = np.array([_encode(config) for config, _ in observed], dtype=np.float64)
    ys = np.array([latency for _, latency in observed], dtype=np.float64)
    x_mean, x_std = xs.mean(axis=0), xs.std(axis=0) + 1e-9
    y_mean, y_std = ys.mean(), ys.std() + 1e-9
    xs_n = (xs - x_mean) / x_std
    ys_n = (ys - y_mean) / y_std

    length = 0.8
    dist = np.sum((xs_n[:, None, :] - xs_n[None, :, :]) ** 2, axis=-1)
    kernel = np.exp(-0.5 * dist / length**2) + 1e-6 * np.eye(len(xs_n))
    try:
        chol = np.linalg.cholesky(kernel)
        alpha = np.linalg.solve(chol.T, np.linalg.solve(chol, ys_n))
    except np.linalg.LinAlgError:
        return 0

    best = float(ys_n.min())
    best_ei = -1e9
    best_index = 0
    for index, config in enumerate(pool):
        x = (np.array(_encode(config)) - x_mean) / x_std
        k_star = np.exp(-0.5 * np.sum((xs_n - x) ** 2, axis=1) / length**2)
        mu = float(k_star @ alpha)
        try:
            v = np.linalg.solve(chol, k_star)
        except np.linalg.LinAlgError:
            continue
        sigma = float(np.sqrt(max(1e-12, 1.0 - v @ v)))
        improvement = best - mu
        z = improvement / sigma
        from math import erf, exp, sqrt

        ei = improvement * 0.5 * (1 + erf(z / sqrt(2))) + sigma * exp(-0.5 * z * z) / sqrt(2 * math.pi)
        if ei > best_ei:
            best_ei = ei
            best_index = index
    return best_index


def _mutate(parent: dict, values: dict, rng: random.Random) -> dict:
    import copy

    child = copy.deepcopy(parent)
    keys = list(values.keys())
    for key in rng.sample(keys, k=min(3, len(keys))):
        child[key] = rng.choice(values[key])
    return child
