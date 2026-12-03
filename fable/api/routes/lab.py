"""Kernel Lab routes: execute, verify, benchmark, autotune and profile."""

from __future__ import annotations

import time
from types import SimpleNamespace

import torch
from fastapi import APIRouter, HTTPException

from fable.api.schemas import (
    AutotuneRequest,
    BenchmarkRequest,
    ExecuteRequest,
    LabWorkload,
    ProfilerRequest,
    VerifyRequest,
)
from fable.api.workloads import LabRuntime, build_lab_runtime
from fable.benchmark.evidence import (
    first_call_timing,
    kernel_snapshot,
    mlp_launch_geometry,
    strategy_evidence,
)
from fable.benchmark.harness import compare, environment_snapshot, measure, summarize_ms
from fable.compiler.patterns import FusionCandidate
from fable.core.errors import FableError
from fable.correctness.metrics import compare_tensors
from fable.kernels.triton_ops import KernelConfig, last_compiled_metadata
from fable.optimizer import cache as autotune_cache
from fable.optimizer.autotune import STRATEGIES, Autotuner
from fable.store import count_experiments, list_experiments, save_experiment

router = APIRouter(prefix="/api", tags=["lab"])


def _sync(device: str) -> None:
    if device.startswith("cuda"):
        torch.cuda.synchronize()


def _bench_view(record: dict | None) -> SimpleNamespace | None:
    """Adapt a serialized benchmark record back to the shape evidence builders read."""
    if not record:
        return None
    return SimpleNamespace(
        stats=record.get("stats") or {},
        notes=record.get("notes") or [],
        device=record.get("device"),
        warmup=record.get("warmup"),
        reps=record.get("reps"),
    )


def _benchmark_evidence(runtime: LabRuntime, payload: dict) -> list[dict]:
    rows: list[dict] = []
    baseline = _bench_view(payload.get("baseline"))
    if baseline is not None:
        rows.append(
            strategy_evidence(
                strategy="baseline",
                path="pytorch_eager",
                device=runtime.device,
                config=None,
                first_call=None,
                bench=baseline,
                correctness=None,
                kernels=[],
                geometry={
                    "available": False,
                    "reason": "PyTorch eager execution has no FABLE launch configuration.",
                },
            )
        )
    optimized = payload.get("optimized")
    if not optimized:
        return rows
    kernel_name = "matmul" if runtime.kernel in {"matmul", "matmul_gelu"} else runtime.kernel
    config = payload.get("config")
    rows.append(
        strategy_evidence(
            strategy="single_kernel",
            path="fused_single",
            device=runtime.device,
            config=config,
            first_call=first_call_timing(optimized.get("first_call_ms")),
            bench=_bench_view(optimized),
            correctness=payload.get("correctness"),
            kernels=[kernel_snapshot(kernel_name)],
            geometry=(
                mlp_launch_geometry(
                    runtime.dims, config, environment_snapshot().get("gpu_multiprocessor_count")
                )
                if runtime.kernel == "fused_mlp"
                else {
                    "available": False,
                    "reason": "Launch-grid derivation is implemented for the fused-MLP kernel only.",
                }
            ),
        )
    )
    return rows


def _lab_candidate(workload: LabWorkload) -> FusionCandidate:
    if workload.kernel in {"matmul", "matmul_gelu"}:
        kernel = "matmul_gelu"
        dims = {"M": workload.M, "K": workload.K, "H": workload.N, "N": workload.N}
    else:
        kernel = "fused_mlp"
        dims = {"M": workload.M, "K": workload.K, "H": workload.H, "N": workload.N}
    return FusionCandidate(
        pattern=f"lab_{workload.kernel}",
        label=f"Kernel Lab {workload.kernel}",
        kernel=kernel,
        op_ids=["lab"],
        activation=workload.activation,
        gated=workload.gated,
        dims=dims,
        dtype=workload.dtype,
    )


def _evaluate_lab(runtime: LabRuntime, reference_output: torch.Tensor, *, warmup: int, reps: int):
    def evaluate(config: dict) -> dict:
        try:
            output = runtime.run(config)
            _sync(runtime.device)
            metrics = compare_tensors(reference_output, output)
            if not metrics["allclose"]:
                return {
                    "ok": False,
                    "latency_ms": None,
                    "correctness": metrics,
                    "error": f"Numerical mismatch: max_abs={metrics['max_abs_error']:.3e}",
                }
            result = measure(
                lambda: runtime.run(config),
                label="autotune",
                device=runtime.device,
                warmup=warmup,
                reps=reps,
                backend="triton",
                dims=runtime.dims,
                dtype=runtime.dtype,
                config=config,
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


def _run_once(runtime: LabRuntime, config: dict | None, warmup: int, reps: int, *, baseline: bool) -> dict:
    first_start = time.perf_counter()
    output = runtime.run(config)
    _sync(runtime.device)
    first_call_ms = (time.perf_counter() - first_start) * 1000.0
    reference_output = runtime.reference()
    _sync(runtime.device)
    correctness = compare_tensors(reference_output, output)
    payload = {
        "kernel": runtime.kernel,
        "device": runtime.device,
        "execution_mode": "cuda" if runtime.device.startswith("cuda") else "cpu",
        "dtype": runtime.dtype,
        "dims": runtime.dims,
        "config": config or runtime.config,
        "allocated_bytes": runtime.allocated_bytes,
        "correctness": correctness,
        "verified": correctness["allclose"],
        "notes": runtime.notes,
    }
    if not correctness["allclose"]:
        payload["note"] = (
            "The kernel output did not match the PyTorch reference within tolerance; "
            "no performance number is reported for an incorrect kernel."
        )
        return payload

    optimized = measure(
        lambda: runtime.run(config),
        label="fable_triton",
        device=runtime.device,
        warmup=warmup,
        reps=reps,
        first_call_ms=first_call_ms,
        backend="triton",
        dims=runtime.dims,
        dtype=runtime.dtype,
        config=config or runtime.config,
    )
    payload["optimized"] = optimized.as_dict(include_samples=True)
    payload["kernel_metadata"] = last_compiled_metadata("matmul" if runtime.kernel in {"matmul", "matmul_gelu"} else runtime.kernel)

    if baseline:
        reference_bench = measure(
            runtime.reference,
            label="pytorch_reference",
            device=runtime.device,
            warmup=warmup,
            reps=reps,
            backend="pytorch",
            dims=runtime.dims,
            dtype=runtime.dtype,
        )
        payload["baseline"] = reference_bench.as_dict(include_samples=True)
        payload["comparison"] = compare(reference_bench, optimized)
        payload["speedup"] = payload["comparison"]["speedup"]
    return payload


@router.post("/execute")
def execute(request: ExecuteRequest) -> dict:
    try:
        runtime = build_lab_runtime(request.workload)
    except FableError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    try:
        output = runtime.run(runtime.config)
        _sync(runtime.device)
        stats = {
            "shape": list(output.shape),
            "dtype": str(output.dtype).replace("torch.", ""),
            "finite": bool(torch.isfinite(output).all().item()),
            "min": float(output.min().item()),
            "max": float(output.max().item()),
            "mean": float(output.mean().item()),
        }
        timing = measure(
            lambda: runtime.run(runtime.config),
            label="fable_triton",
            device=runtime.device,
            warmup=request.workload.warmup,
            reps=request.workload.reps,
            backend="triton",
            dims=runtime.dims,
            dtype=runtime.dtype,
            config=runtime.config,
        )
        return {
            "kernel": runtime.kernel,
            "device": runtime.device,
            "dims": runtime.dims,
            "config": runtime.config,
            "output": stats,
            "timing": timing.as_dict(include_samples=False),
            "environment": environment_snapshot(),
        }
    except FableError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    finally:
        runtime.cleanup()


@router.post("/verify")
def verify(request: VerifyRequest) -> dict:
    try:
        runtime = build_lab_runtime(request.workload)
    except FableError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    try:
        output = runtime.run(runtime.config)
        reference_output = runtime.reference()
        _sync(runtime.device)
        metrics = compare_tensors(reference_output, output, rtol=request.rtol, atol=request.atol)
        return {
            "kernel": runtime.kernel,
            "dims": runtime.dims,
            "dtype": runtime.dtype,
            "metrics": metrics,
            "verified": metrics["allclose"],
            "exact": metrics["exact_equal"],
            "note": (
                "Exact equality is reported separately from tolerance-based equivalence; "
                "floating-point reordering makes bitwise identity uncommon."
            ),
        }
    finally:
        runtime.cleanup()


@router.post("/benchmark")
def benchmark(request: BenchmarkRequest) -> dict:
    workload = request.workload
    try:
        runtime = build_lab_runtime(workload)
    except FableError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    try:
        payload = _run_once(runtime, runtime.config, workload.warmup, workload.reps, baseline=request.include_baseline)
        payload["environment"] = environment_snapshot()
        payload["experiment_id"] = save_experiment(
            kind="benchmark",
            kernel=runtime.kernel,
            workload={"dims": runtime.dims, "dtype": runtime.dtype, "activation": workload.activation, "gated": workload.gated},
            config=payload.get("config"),
            result={
                "speedup": payload.get("speedup"),
                "optimized_median_ms": (payload.get("optimized") or {}).get("stats", {}).get("median_ms"),
                "baseline_median_ms": (payload.get("baseline") or {}).get("stats", {}).get("median_ms"),
                "first_call_ms": (payload.get("optimized") or {}).get("first_call_ms"),
                "timing": {
                    "first_call_ms": (payload.get("optimized") or {}).get("first_call_ms"),
                    "compile_time_ms_semantics": "first_call_including_compilation",
                    "compile_only_ms": None,
                    "launch_overhead_ms": None,
                },
            },
            correctness=payload.get("correctness"),
            environment=environment_snapshot(),
            evidence=_benchmark_evidence(runtime, payload),
        )
        return payload
    finally:
        runtime.cleanup()


@router.post("/autotune")
def autotune(request: AutotuneRequest) -> dict:
    workload = request.workload
    if workload.kernel not in {"fused_mlp", "matmul", "matmul_gelu"}:
        raise HTTPException(
            status_code=400,
            detail="Autotuning is implemented for GEMM-shaped kernels (fused_mlp, matmul, matmul_gelu).",
        )
    if request.strategy not in STRATEGIES:
        raise HTTPException(status_code=400, detail=f"Unknown strategy; supported: {STRATEGIES}")
    try:
        runtime = build_lab_runtime(workload)
    except FableError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    started = time.perf_counter()
    try:
        reference_output = runtime.reference()
        _sync(runtime.device)
        evaluate = _evaluate_lab(
            runtime,
            reference_output,
            warmup=max(2, workload.warmup // 2),
            reps=max(5, workload.reps // 2),
        )
        baseline = measure(
            runtime.reference,
            label="pytorch_reference",
            device=runtime.device,
            warmup=workload.warmup,
            reps=workload.reps,
            backend="pytorch",
            dims=runtime.dims,
            dtype=runtime.dtype,
        )
        candidate = _lab_candidate(workload)
        tuner = Autotuner(
            evaluate,
            candidate,
            strategy=request.strategy,
            max_candidates=request.max_candidates,
            baseline_latency_ms=baseline.median_ms,
            use_cache=True,
            seed=request.seed,
        ).run()
        payload = tuner.as_dict()
        payload["baseline"] = baseline.as_dict(include_samples=False)
        payload["elapsed_s"] = round(time.perf_counter() - started, 2)
        payload["strategy_note"] = {
            "grid": "Deterministic ordered sweep of the pruned configuration space.",
            "random": "Uniform random sample from feasible configurations (seeded).",
            "bayes": "Gaussian-process surrogate with expected-improvement acquisition.",
            "evolutionary": "Mutation/selection over measured latency.",
            "grpo": "Experimental group-relative policy optimisation over categorical config choices.",
        }[request.strategy]
        payload["experiment_id"] = save_experiment(
            kind="autotune",
            kernel=runtime.kernel,
            strategy=request.strategy,
            workload={"dims": runtime.dims, "dtype": runtime.dtype, "activation": workload.activation, "gated": workload.gated},
            config=payload.get("best_config"),
            result={
                "best_latency_ms": payload.get("best_latency_ms"),
                "speedup": payload.get("speedup"),
                "trials": len(payload.get("trials") or []),
            },
            correctness=None,
            environment=environment_snapshot(),
        )
        return payload
    finally:
        runtime.cleanup()


def _powers_of_two(start: int, limit: int, steps: int) -> list[int]:
    values = []
    value = start
    while value <= limit and len(values) < steps:
        values.append(value)
        value *= 2
    if not values:
        values = [min(start, limit)]
    return values


@router.post("/profiler")
def profiler(request: ProfilerRequest) -> dict:
    base = request.model_dump(exclude={"m_values", "max_k", "max_n", "k_steps", "n_steps"})
    k_values = _powers_of_two(128, request.max_k, request.k_steps)
    n_values = _powers_of_two(128, request.max_n, request.n_steps)
    fixed_k = k_values[-1]
    fixed_n = n_values[-1]

    points = []
    for m in request.m_values:
        points.append(("M sweep", m, fixed_k, fixed_n))
    for k in k_values:
        points.append(("K sweep", 256 if 256 in request.m_values else request.m_values[-1], k, fixed_n))
    for n in n_values:
        points.append(("N sweep", 256 if 256 in request.m_values else request.m_values[-1], fixed_k, n))

    results = []
    for label, m, k, n in points:
        workload = LabWorkload(
            kernel=request.kernel,
            M=m,
            K=k,
            H=max(k, 1024) if request.kernel == "fused_mlp" else k,
            N=n,
            dtype=request.dtype,
            activation=request.activation,
            gated=request.gated,
            device=request.device,
            warmup=3,
            reps=request.reps,
        )
        try:
            runtime = build_lab_runtime(workload)
        except FableError as exc:
            results.append({"sweep": label, "M": m, "K": k, "N": n, "error": str(exc)})
            continue
        try:
            output = runtime.run(runtime.config)
            reference_output = runtime.reference()
            _sync(runtime.device)
            metrics = compare_tensors(reference_output, output)
            fused = measure(
                lambda: runtime.run(runtime.config),
                label="fable_triton",
                device=runtime.device,
                warmup=3,
                reps=request.reps,
                backend="triton",
                dims=runtime.dims,
                dtype=runtime.dtype,
                config=runtime.config,
            )
            baseline = measure(
                runtime.reference,
                label="pytorch_reference",
                device=runtime.device,
                warmup=3,
                reps=request.reps,
                backend="pytorch",
                dims=runtime.dims,
                dtype=runtime.dtype,
            )
            results.append(
                {
                    "sweep": label,
                    "M": m,
                    "K": k,
                    "N": n,
                    "fused_ms": fused.median_ms,
                    "baseline_ms": baseline.median_ms,
                    "speedup": baseline.median_ms / fused.median_ms if fused.median_ms > 0 else None,
                    "max_abs_error": metrics["max_abs_error"],
                    "verified": metrics["allclose"],
                }
            )
        except Exception as exc:
            results.append({"sweep": label, "M": m, "K": k, "N": n, "error": f"{type(exc).__name__}: {exc}"})
        finally:
            runtime.cleanup()

    save_experiment(
        kind="profile",
        kernel=request.kernel,
        workload={"dtype": request.dtype, "gated": request.gated, "activation": request.activation},
        result={"points": results},
        environment=environment_snapshot(),
    )
    return {
        "kernel": request.kernel,
        "dtype": request.dtype,
        "device": base.get("device", "auto"),
        "points": results,
        "note": "Every point verifies against PyTorch before its timing is reported.",
    }


@router.get("/benchmark/results")
def benchmark_results(limit: int = 25) -> dict:
    return {"results": list_experiments(limit=limit, kind="benchmark")}


@router.get("/optimization/history")
def optimization_history(limit: int = 25) -> dict:
    return {"history": list_experiments(limit=limit, kind="optimize")}


@router.get("/metrics")
def metrics() -> dict:
    entries = autotune_cache.all_entries()
    cached_latencies = [e.get("latency_ms") for e in entries.values() if e.get("latency_ms")]
    return {
        "experiments": count_experiments(),
        "autotune_cache_entries": len(entries),
        "autotune_cache_median_ms": summarize_ms(cached_latencies).get("median_ms") if cached_latencies else None,
        "recent_benchmarks": list_experiments(limit=10, kind="benchmark"),
        "recent_optimizations": list_experiments(limit=10, kind="optimize"),
        "environment": environment_snapshot(),
    }
