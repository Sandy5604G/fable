"""Orchestration layer shared by the SDK, CLI and API.

The engine wires capture -> pattern detection -> fusion planning -> execution ->
correctness -> benchmarking -> autotuning. It records what actually ran and
refuses to present an "optimized" number when the fused path could not be
executed or did not pass verification.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

import torch

from fable.benchmark.evidence import (
    first_call_timing,
    kernel_snapshot,
    mlp_launch_geometry,
    strategy_evidence,
)
from fable.benchmark.harness import BenchmarkResult, compare, environment_snapshot, measure
from fable.capture.ast_analyzer import analyze_file as analyze_file_ast
from fable.capture.ast_analyzer import analyze_source as analyze_source_ast
from fable.capture.fx_capture import CaptureResult, capture_module
from fable.compiler.executor import CandidateExecutor
from fable.compiler.fusion import CompilePlan, build_plan
from fable.compiler.patterns import PatternReport, detect_patterns
from fable.core.device import get_gpu_info
from fable.core.errors import FableError
from fable.correctness.metrics import compare_tensors
from fable.hardware import estimate_mlp_bytes, plan_execution
from fable.optimizer.autotune import AutotuneResult, Autotuner, evaluator_for_executor
from fable import store

SOURCE_KINDS = {"fx", "ast"}


def _shape_from_arg(value) -> tuple[int, ...]:
    if isinstance(value, torch.Tensor):
        return tuple(value.shape)
    if isinstance(value, int):
        return (value,)
    if isinstance(value, (tuple, list)) and all(isinstance(v, int) for v in value):
        return tuple(value)
    raise FableError(
        "example_inputs must be a tensor or a shape tuple of ints, e.g. (1, 128) or torch.randn(1, 128)."
    )


def build_example_inputs(spec, *, dtype: torch.dtype = torch.float32, device: str = "cpu") -> tuple:
    """Accept a tensor, a shape tuple, or a list of either and return tensors.

    Existing tensors keep their device; newly created tensors go to ``device``.
    """
    if spec is None:
        raise FableError("An example input (tensor or shape) is required to capture the model.")
    if isinstance(spec, torch.Tensor):
        if spec.is_floating_point() and spec.dtype != dtype:
            return (spec.to(dtype=dtype),)
        return (spec,)
    if isinstance(spec, (tuple, list)) and spec and not all(isinstance(v, int) for v in spec):
        tensors = []
        for item in spec:
            tensors.extend(build_example_inputs(item, dtype=dtype, device=device))
        return tuple(tensors)
    shape = _shape_from_arg(spec)
    if not shape:
        raise FableError("Example input shape must not be empty.")
    return (torch.randn(*shape, dtype=dtype, device=device),)


def model_device(model: torch.nn.Module) -> str:
    try:
        return str(next(model.parameters()).device)
    except StopIteration:
        try:
            return str(next(model.buffers()).device)
        except StopIteration:
            return "cpu"


def _move_model(model: torch.nn.Module, device: str, notes: list[str]) -> None:
    try:
        parameter = next(model.parameters())
        current = str(parameter.device)
    except StopIteration:
        return
    if current != device:
        model.to(device)
        notes.append(f"Model parameters were moved from {current} to {device} for execution/benchmarking.")


@dataclass
class AnalysisResult:
    capture: CaptureResult
    report: PatternReport
    plan: CompilePlan
    source_kind: str = "fx"
    notes: list[str] = field(default_factory=list)
    execution_plan: dict | None = None

    def summary(self) -> dict:
        non_input = [op for op in self.capture.graph.ops if op.kind != "input"]
        return {
            "model_class": self.capture.model_class,
            "source_kind": self.source_kind,
            "op_count": len(non_input),
            "unsupported_ops": len(self.capture.graph.unsupported_ops()),
            "sequence": [op.kind for op in non_input],
            "best_pattern": self.plan.candidate.pattern if self.plan.candidate else None,
            "decision": self.plan.decision,
            "executable": bool(self.plan.execution.get("executable")),
            "dims": self.plan.candidate.dims if self.plan.candidate else None,
            "dtype": self.plan.candidate.dtype if self.plan.candidate else None,
            "candidate_count": len(self.report.candidates),
            "gpu": get_gpu_info().as_dict(),
            "execution_plan": self.execution_plan,
        }

    def as_dict(self) -> dict:
        return {
            "summary": self.summary(),
            "graph": self.capture.graph.as_dict(),
            "capture": {
                "model_class": self.capture.model_class,
                "notes": self.capture.notes,
                "example_shapes": [list(s) for s in self.capture.example_shapes],
                "param_shapes": {k: list(v) for k, v in self.capture.param_shapes.items()},
                "fx_code": self.capture.fx_code,
            },
            "patterns": self.report.as_dict(),
            "plan": self.plan.as_dict(),
            "execution_plan": self.execution_plan,
            "notes": self.notes,
            "environment": environment_snapshot(),
        }


@dataclass
class OptimizationResult:
    analysis: AnalysisResult
    executed: bool = False
    correctness: dict | None = None
    baseline: BenchmarkResult | None = None
    optimized: BenchmarkResult | None = None
    comparison: dict | None = None
    autotune: AutotuneResult | None = None
    best_config: dict | None = None
    compile_time_ms: float | None = None
    first_call_ms: float | None = None
    block_first_call_ms: float | None = None
    kernel_metadata: dict | None = None
    strategies: dict | None = None
    strategy_evidence: list[dict] | None = None
    execution_strategy: str | None = None
    execution_plan: dict | None = None
    notes: list[str] = field(default_factory=list)
    experiment_id: int | None = None
    executor: CandidateExecutor | None = field(default=None, repr=False)

    @property
    def speedup(self) -> float | None:
        return (self.comparison or {}).get("speedup")

    def as_dict(self) -> dict:
        return {
            "analysis": self.analysis.as_dict(),
            "executed": self.executed,
            "correctness": self.correctness,
            "verified": bool(self.correctness and self.correctness.get("allclose")),
            "baseline": self.baseline.as_dict(include_samples=True) if self.baseline else None,
            "optimized": self.optimized.as_dict(include_samples=True) if self.optimized else None,
            "comparison": self.comparison,
            "speedup": self.speedup,
            "autotune": self.autotune.as_dict() if self.autotune else None,
            "best_config": self.best_config,
            "compile_time_ms": self.compile_time_ms,
            "first_call_ms": self.first_call_ms,
            "block_first_call_ms": self.block_first_call_ms,
            "timing_semantics": {
                "compile_time_ms": (
                    "Kept for compatibility; equals first_call_ms and covers compilation plus the first "
                    "kernel execution. It is not a compile-only measurement."
                ),
                "first_call_ms": "The first fused-kernel call, including Triton compilation.",
                "block_first_call_ms": "The first block-pipeline call, including compilation of its kernels.",
                "compile_only_ms": None,
                "launch_overhead_ms": None,
            },
            "kernel_metadata": self.kernel_metadata,
            "strategies": self.strategies,
            "strategy_evidence": self.strategy_evidence,
            "execution_strategy": self.execution_strategy,
            "execution_plan": self.execution_plan,
            "notes": self.notes,
            "experiment_id": self.experiment_id,
            "environment": environment_snapshot(),
        }


def analyze_model(
    model: torch.nn.Module,
    example_inputs,
    *,
    device: str | None = None,
    dtype: torch.dtype = torch.float32,
) -> AnalysisResult:
    """Capture a model and produce fusion candidates plus a compile plan.

    The model is never moved here. Example tensors are aligned to the model's
    current device because ShapeProp executes the forward pass.
    """
    if not isinstance(model, torch.nn.Module):
        raise FableError("analyze_model expects an nn.Module instance.")
    notes: list[str] = []
    target = model_device(model)
    tensors = build_example_inputs(example_inputs, dtype=dtype)
    tensors = tuple(t.to(target) if isinstance(t, torch.Tensor) and str(t.device) != target else t for t in tensors)
    capture = capture_module(model, tensors)
    notes.append(f"Shapes were propagated by executing the traced forward pass on {target}.")
    report = detect_patterns(capture.graph)
    plan = build_plan(capture.graph, report)
    return AnalysisResult(
        capture=capture,
        report=report,
        plan=plan,
        source_kind="fx",
        notes=notes + capture.notes,
    )


def analyze_source(source: str | None = None, *, file_path: str | None = None) -> AnalysisResult:
    """Static AST analysis. No code is executed; runtime shapes stay unknown."""
    if file_path:
        analysis = analyze_file_ast(file_path)
    elif source is not None:
        analysis = analyze_source_ast(source)
    else:
        raise FableError("analyze_source requires either source text or a file path.")
    graph = analysis.to_graph()
    report = detect_patterns(graph)
    plan = build_plan(graph, report)
    capture = CaptureResult(
        graph=graph,
        model_class=analysis.class_name,
        model_source=analysis.source,
        notes=list(analysis.notes),
    )
    result = AnalysisResult(capture=capture, report=report, plan=plan, source_kind="ast")
    result.notes.extend(analysis.notes)
    return result


def _time_first_call(fn, device: str = "cpu") -> tuple[Any, float | None]:
    """Run ``fn`` once and return its output with first-call time.

    CUDA events are only used when the workload actually runs on CUDA; a
    CPU-selected run on a GPU host must not be timed with GPU events.
    """
    on_cuda = str(device).startswith("cuda") and torch.cuda.is_available()
    if on_cuda:
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        output = fn()
        end.record()
        torch.cuda.synchronize()
        return output, start.elapsed_time(end)
    start_ns = time.perf_counter_ns()
    output = fn()
    return output, (time.perf_counter_ns() - start_ns) / 1e6


def optimize_model(
    model: torch.nn.Module,
    example_inputs,
    *,
    device: str | None = None,
    strategy: str = "grid",
    max_candidates: int | None = None,
    warmup: int | None = None,
    reps: int | None = None,
    autotune: bool = True,
    benchmark: bool = True,
    verify: bool = True,
    persist: bool = True,
) -> OptimizationResult:
    """Full optimization pipeline with correctness gating."""
    if not isinstance(model, torch.nn.Module):
        raise FableError("optimize_model expects an nn.Module instance.")
    requested_device = device
    initial_plan = plan_execution(requested_device, dtype="float32", requires_triton=True)
    if initial_plan.mode == "unsupported":
        message = (initial_plan.error or {}).get("message") or "The requested device cannot execute this workload."
        raise FableError(message)

    warmup = warmup if warmup is not None else 10
    reps = reps if reps is not None else 30

    notes: list[str] = []
    # Capture on CPU: analysis does not need the accelerator, and probing the
    # workload before moving tensors lets FABLE check memory fit first.
    _move_model(model, "cpu", notes)
    model.eval()

    inputs = build_example_inputs(example_inputs, dtype=torch.float32, device="cpu")
    analysis = analyze_model(model, inputs, device="cpu")
    candidate = analysis.plan.candidate

    required_bytes = None
    dtype_name = (candidate.dtype if candidate else "float32") or "float32"
    if candidate is not None and candidate.kernel == "fused_mlp":
        dims = candidate.dims or {}
        required_bytes = estimate_mlp_bytes(
            int(dims.get("M") or 1),
            int(dims.get("K") or 1),
            int(dims.get("H") or 1),
            int(dims.get("N") or 1),
            dtype_name,
            bool(candidate.gated),
        )
    plan = plan_execution(
        requested_device,
        dtype=dtype_name,
        required_bytes=required_bytes,
        requires_triton=True,
    )
    if plan.mode == "unsupported":
        message = (plan.error or {}).get("message") or "This workload does not fit the available device."
        raise FableError(message)

    analysis.execution_plan = plan.as_dict()
    device = plan.selected_device or "cpu"
    _move_model(model, device, notes)
    inputs = build_example_inputs(example_inputs, dtype=torch.float32, device=device)
    result = OptimizationResult(
        analysis=analysis,
        execution_plan=plan.as_dict(),
        notes=notes + list(analysis.notes),
    )
    if plan.error:
        result.notes.append(plan.error["message"])
    result.notes.extend(plan.warnings)

    executable = bool(analysis.plan.execution.get("executable"))
    if not executable:
        reason = analysis.plan.execution.get("reason") or "The candidate is not executable as a full model."
        result.notes.append("No measured speedup is reported: " + reason)
        if persist:
            result.experiment_id = _persist(result)
        return result

    executor = CandidateExecutor(model, inputs, analysis.capture.graph, candidate, device=device)
    result.executor = executor

    if plan.mode != "triton_cuda":
        # The request is satisfiable, but not with a fused kernel on this machine.
        # Measure the real PyTorch baseline on the selected device and stop; no
        # optimized latency or speedup is claimed.
        result.execution_strategy = plan.mode
        result.notes.append(
            f"No FABLE kernel was executed (mode: {plan.mode}). Only the PyTorch baseline is measured "
            f"on {device}."
        )
        if benchmark:
            result.baseline = measure(
                lambda: executor.reference(),
                label="pytorch_reference",
                device=device,
                warmup=warmup,
                reps=reps,
                backend="pytorch",
                dims=candidate.dims if candidate else None,
                dtype=dtype_name,
            )
        if persist:
            result.experiment_id = _persist(result)
        return result

    config = analysis.plan.config or None
    fused_output, first_call_ms = _time_first_call(lambda: executor.forward(config=config), device=device)
    # Captured before autotuning compiles further variants, so the record
    # describes this strategy's first execution, not a later trial.
    single_kernels = [kernel_snapshot(candidate.kernel or "fused_mlp")]
    result.compile_time_ms = first_call_ms
    result.first_call_ms = first_call_ms
    result.kernel_metadata = single_kernels[0].get("metadata")

    reference_output = executor.reference()
    correctness = compare_tensors(reference_output, fused_output)
    result.correctness = correctness
    result.executed = True
    if verify and not correctness["allclose"]:
        result.notes.append(
            "Fused kernel output failed numerical verification; refusing to benchmark or tune an incorrect kernel."
        )
        return result

    if not benchmark:
        result.best_config = config
        return result

    # Baseline: the user's PyTorch model on the same device, same harness, same warm-up.
    baseline = measure(
        lambda: executor.reference(),
        label="pytorch_reference",
        device=device,
        warmup=warmup,
        reps=reps,
        backend="pytorch",
        dims=candidate.dims,
        dtype=dtype_name,
    )
    result.baseline = baseline

    tuner: AutotuneResult | None = None
    chosen_config = config
    if autotune:
        evaluate = evaluator_for_executor(executor, reference_output, warmup=max(3, warmup // 2), reps=max(10, reps // 2))
        tuner = Autotuner(
            evaluate,
            candidate,
            strategy=strategy,
            max_candidates=max_candidates,
            baseline_latency_ms=baseline.median_ms,
            use_cache=True,
        ).run()
        result.autotune = tuner
        result.notes.extend(tuner.notes)
        if tuner.best_config:
            chosen_config = tuner.best_config
    result.best_config = chosen_config

    fused_bench = measure(
        lambda: executor.forward(config=chosen_config),
        label="fable_fused_single_kernel",
        device=device,
        warmup=warmup,
        reps=reps,
        compile_time_ms=first_call_ms,
        first_call_ms=first_call_ms,
        backend="triton",
        dims=candidate.dims,
        dtype=dtype_name,
        config=chosen_config,
    )
    strategies = {
        "single_kernel": {
            "median_ms": fused_bench.median_ms,
            "correctness": correctness,
        }
    }
    optimized = fused_bench
    used = "single_kernel"

    sm_count = environment_snapshot().get("gpu_multiprocessor_count")
    evidence_items = [
        _baseline_strategy_evidence(baseline, device),
        strategy_evidence(
            strategy="single_kernel",
            path="fused_single",
            device=device,
            config=chosen_config,
            first_call=first_call_timing(first_call_ms),
            bench=fused_bench,
            correctness=correctness,
            kernels=single_kernels,
            geometry=mlp_launch_geometry(candidate.dims, chosen_config, sm_count),
            notes=[
                "The kernel metadata snapshot is Triton's last compiled variant for this kernel name; "
                "it is not keyed to the measured configuration."
            ],
        ),
    ]

    if candidate.kernel == "fused_mlp":
        try:
            block_output, block_first_call_ms = _time_first_call(
                lambda: executor.forward(strategy="block"), device=device
            )
            result.block_first_call_ms = block_first_call_ms
            block_kernels = [kernel_snapshot("matmul")]
            if candidate.gated:
                block_kernels.append(kernel_snapshot("gated_elementwise"))
            block_correctness = compare_tensors(reference_output, block_output)
            block_bench = measure(
                lambda: executor.forward(strategy="block"),
                label="fable_block_pipeline",
                device=device,
                warmup=warmup,
                reps=reps,
                compile_time_ms=block_first_call_ms,
                first_call_ms=block_first_call_ms,
                backend="triton",
                dims=candidate.dims,
                dtype=dtype_name,
                config={"strategy": "block_pipeline"},
            )
            strategies["block_pipeline"] = {
                "median_ms": block_bench.median_ms,
                "correctness": block_correctness,
            }
            evidence_items.append(
                strategy_evidence(
                    strategy="block_pipeline",
                    path="block_pipeline",
                    device=device,
                    config={"strategy": "block_pipeline"},
                    first_call=first_call_timing(block_first_call_ms),
                    bench=block_bench,
                    correctness=block_correctness,
                    kernels=block_kernels,
                    geometry={
                        "available": False,
                        "reason": (
                            "The block pipeline launches its matmuls with kernel-internal default "
                            "configurations that this run does not record, so no launch grid is derived."
                        ),
                    },
                    notes=[
                        "The kernel metadata snapshot is Triton's last compiled variant for the named "
                        "kernel; the block pipeline compiles more than one matmul variant."
                    ],
                )
            )
            if block_correctness["allclose"] and block_bench.median_ms < fused_bench.median_ms:
                optimized = block_bench
                used = "block_pipeline"
        except FableError as exc:
            result.notes.append(f"Block-pipeline comparison skipped: {exc}")

    result.strategy_evidence = evidence_items
    result.strategies = strategies
    result.execution_strategy = used
    result.optimized = optimized
    result.comparison = compare(baseline, optimized)
    if len(strategies) > 1:
        result.notes.append(
            "Both execution strategies were measured on this device: "
            + ", ".join(f"{name} {data['median_ms']:.4f} ms" for name, data in strategies.items())
            + f". FABLE reports the faster verified strategy ({used}); no speedup is assumed."
        )
    if result.speedup is not None and result.speedup < 1.0:
        result.notes.append(
            f"The best FABLE strategy was slower than the PyTorch baseline at this shape "
            f"({result.speedup:.2f}x). This is reported as measured; FABLE does not claim a "
            "speedup that the hardware does not produce. Larger M amortises launch overhead better."
        )

    if persist:
        result.experiment_id = _persist(result)
    return result


def _baseline_strategy_evidence(bench: BenchmarkResult, device: str) -> dict:
    return strategy_evidence(
        strategy="baseline",
        path="pytorch_eager",
        device=device,
        config=None,
        first_call=None,
        bench=bench,
        correctness=None,
        kernels=[],
        geometry={
            "available": False,
            "reason": "PyTorch eager execution has no FABLE launch configuration or Triton kernel record.",
        },
        notes=["The baseline is the reference arm; the fused kernel is verified against its output."],
    )


def _persist(result: OptimizationResult) -> int:
    analysis = result.analysis
    candidate = analysis.plan.candidate
    workload = {
        "model_class": analysis.capture.model_class,
        "dims": candidate.dims if candidate else None,
        "dtype": candidate.dtype if candidate else None,
        "activation": candidate.activation if candidate else None,
        "gated": candidate.gated if candidate else None,
        "example_shapes": [list(s) for s in analysis.capture.example_shapes],
        "model_source": analysis.capture.model_source,
        "param_shapes": {
            name: list(shape) for name, shape in (analysis.capture.param_shapes or {}).items()
        },
    }
    evidence = list(result.strategy_evidence or [])
    if not evidence and result.baseline is not None:
        evidence = [_baseline_strategy_evidence(result.baseline, result.baseline.device)]
    return store.save_experiment(
        kind="optimize",
        kernel=candidate.kernel if candidate else None,
        strategy=result.autotune.strategy if result.autotune else None,
        workload=workload,
        config=result.best_config,
        result={
            "speedup": result.speedup,
            "baseline_median_ms": result.baseline.median_ms if result.baseline else None,
            "optimized_median_ms": result.optimized.median_ms if result.optimized else None,
            "comparison": result.comparison,
            "execution_strategy": result.execution_strategy,
            "execution_plan_mode": (result.execution_plan or {}).get("mode"),
            "device": (result.execution_plan or {}).get("selected_device"),
            "strategies": {
                name: data["median_ms"] for name, data in (result.strategies or {}).items()
            },
            "compile_time_ms": result.compile_time_ms,
            "first_call_ms": result.first_call_ms,
            "block_first_call_ms": result.block_first_call_ms,
            "timing": {
                "first_call_ms": result.first_call_ms,
                "block_first_call_ms": result.block_first_call_ms,
                "compile_time_ms_semantics": "first_call_including_compilation",
                "compile_only_ms": None,
                "launch_overhead_ms": None,
            },
        },
        correctness=result.correctness,
        environment=environment_snapshot(),
        notes="; ".join(result.notes[:6]) or None,
        evidence=evidence,
    )
