"""Public Python SDK.

    import fable
    report = fable.analyze(model, example_inputs=(torch.randn(1, 128),))
    optimized = fable.optimize(model, example_inputs=(torch.randn(1, 128),))
    y = optimized(x)

``fable.optimize`` only reports a speedup when the fused kernel actually ran,
passed numerical verification and was measured against the same PyTorch model
on the same device.
"""

from __future__ import annotations

import json
from pathlib import Path

import torch

from fable.compiler.codegen import export_kernel
from fable.core.errors import FableError
from fable.engine import (
    AnalysisResult,
    OptimizationResult,
    analyze_source,
    optimize_model,
)

__all__ = ["analyze", "optimize", "FableModule", "analyze_source", "AnalysisResult"]


def analyze(
    model: torch.nn.Module,
    example_inputs=None,
    *,
    input_shape: tuple[int, ...] | None = None,
    device: str = "cpu",
) -> AnalysisResult:
    """Capture, analyse and plan a model without executing it."""
    from fable.engine import analyze_model

    inputs = example_inputs if example_inputs is not None else input_shape
    if inputs is None:
        inputs = getattr(model, "example_input_shape", None)
    if inputs is None:
        raise FableError(
            "example_inputs is required. Pass a tensor or shape tuple, e.g. "
            "fable.analyze(model, example_inputs=(1, 128))."
        )
    return analyze_model(model, inputs, device=device)


class FableModule:
    """Result of ``fable.optimize``.

    The object is a thin wrapper around the original model and the captured
    candidate. Calling it runs the fused Triton kernel; if no full-graph
    candidate exists it raises with the compiler's reasons rather than silently
    running something else.
    """

    def __init__(self, model: torch.nn.Module, result: OptimizationResult):
        self.model = model
        self.result = result
        self.plan = result.analysis.plan
        self.report = result.analysis.as_dict()
        self._executor = result.executor

    # -- execution ------------------------------------------------------------

    @property
    def executable(self) -> bool:
        return self.result.executed and self._executor is not None

    @property
    def speedup(self) -> float | None:
        return self.result.speedup

    @property
    def verified(self) -> bool:
        return bool(self.result.correctness and self.result.correctness.get("allclose"))

    def forward(self, *args, **kwargs) -> torch.Tensor:
        if not self.executable:
            reason = self.plan.execution.get("reason") or "No executable full-graph candidate."
            raise FableError(
                "This model cannot be executed through a FABLE kernel: " + reason
            )
        if len(args) > 1 or kwargs:
            raise FableError("Fused execution accepts exactly one input tensor.")
        x = args[0] if args else None
        if x is None:
            raise FableError("An input tensor is required.")
        return self._executor.forward(
            x,
            config=self.result.best_config,
            strategy=self.result.execution_strategy or "fused",
        )

    __call__ = forward

    # -- reporting ------------------------------------------------------------

    def benchmark(self, *, warmup: int = 10, reps: int = 30, device: str | None = None) -> dict:
        """Re-measure baseline and fused path on this machine/device."""
        from fable.benchmark.harness import compare, measure

        if not self.executable:
            raise FableError("Cannot benchmark an optimization that did not produce an executable kernel.")
        target = device or (self._executor.device if self._executor else "cpu")
        candidate = self.result.analysis.plan.candidate if self.result.analysis else None
        reference = self._executor.reference()
        baseline = measure(
            lambda: self._executor.reference(),
            label="pytorch_reference",
            device=target,
            warmup=warmup,
            reps=reps,
            backend="pytorch",
            dims=candidate.dims if candidate else None,
            dtype=candidate.dtype if candidate else None,
        )
        optimized = measure(
            lambda: self._executor.forward(config=self.result.best_config),
            label="fable_fused",
            device=target,
            warmup=warmup,
            reps=reps,
            backend="triton",
            dims=candidate.dims if candidate else None,
            dtype=candidate.dtype if candidate else None,
            config=self.result.best_config,
        )
        self.result.baseline = baseline
        self.result.optimized = optimized
        self.result.comparison = compare(baseline, optimized)
        return {
            "comparison": self.result.comparison,
            "baseline": baseline.as_dict(include_samples=True),
            "optimized": optimized.as_dict(include_samples=True),
            "verified": self.verified,
            "correctness": self.result.correctness,
        }

    def as_dict(self) -> dict:
        return self.result.as_dict()

    def report_dict(self) -> dict:
        return {
            "fable_version": __import__("fable").__version__,
            "optimization": self.result.as_dict(),
            "executable": self.executable,
            "verified": self.verified,
            "speedup": self.speedup,
        }

    def save_report(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.report_dict(), indent=2, default=str), encoding="utf-8")
        return path

    def export_kernel(self, path: str | Path) -> Path:
        """Write a self-contained Python file with the real kernel + launcher."""
        if not self.executable:
            raise FableError("No executable kernel to export.")
        candidate = self.plan.candidate
        return export_kernel(
            path,
            kernel=candidate.kernel,
            dims=candidate.dims,
            dtype=candidate.dtype,
            activation=candidate.activation,
            gated=candidate.gated,
            config=self.result.best_config or self.plan.config,
        )

    def __repr__(self) -> str:
        if not self.executable:
            return f"FableModule(executable=False, decision={self.plan.decision!r})"
        speedup = f"{self.speedup:.2f}x" if self.speedup else "n/a"
        return (
            f"FableModule(kernel={self.plan.candidate.kernel!r}, verified={self.verified}, "
            f"measured_speedup={speedup})"
        )


def optimize(
    model: torch.nn.Module,
    example_inputs=None,
    *,
    input_shape: tuple[int, ...] | None = None,
    device: str | None = None,
    strategy: str = "grid",
    max_candidates: int | None = None,
    warmup: int = 10,
    reps: int = 30,
    autotune: bool = True,
    benchmark: bool = True,
    verify: bool = True,
    persist: bool = True,
) -> FableModule:
    """Optimize a model end to end.

    strategy: ``grid`` | ``random`` | ``bayes`` | ``evolutionary`` | ``grpo``.
    """
    inputs = example_inputs if example_inputs is not None else input_shape
    if inputs is None:
        inputs = getattr(model, "example_input_shape", None)
    if inputs is None:
        raise FableError(
            "example_inputs is required. Pass a tensor or shape tuple, e.g. "
            "fable.optimize(model, example_inputs=(1, 128))."
        )
    result = optimize_model(
        model,
        inputs,
        device=device,
        strategy=strategy,
        max_candidates=max_candidates,
        warmup=warmup,
        reps=reps,
        autotune=autotune,
        benchmark=benchmark,
        verify=verify,
        persist=persist,
    )
    return FableModule(model, result)
