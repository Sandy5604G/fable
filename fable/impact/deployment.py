"""Model Deployment Impact.

FABLE does not profile end-to-end models, so every model-level number here is
``hypothetical``: it combines a measured (or supplied) kernel speedup with a
user-stated model latency and optimized fraction. Kernel and model figures stay
in separate sections so a microbenchmark cannot be read as a model result.
"""

from __future__ import annotations

from fable.explanation.schema import is_finite_number
from fable.impact.amdahl import overall_speedup
from fable.impact.evidence import facts
from fable.impact.model import ImpactError, impact_result
from fable.impact.schema import FORMULAS, MODEL_VERSIONS


def _speedup(*, experiment_id, strategy, kernel_speedup):
    if experiment_id is not None and kernel_speedup is not None:
        raise ImpactError("kernel_speedup", "name either an experiment or a speedup, not both")
    if experiment_id is None and kernel_speedup is None:
        raise ImpactError("kernel_speedup", "an experiment or a measured speedup is required")
    if experiment_id is not None:
        measured = facts(int(experiment_id), strategy)
        return measured["ratio"], [int(experiment_id)], measured["source_measurements"], measured["limitations"], "measured"
    if not is_finite_number(kernel_speedup) or kernel_speedup <= 0:
        raise ImpactError("kernel_speedup", "must be a positive finite number")
    return (
        float(kernel_speedup),
        [],
        {"kernel_speedup": {"field": "caller-supplied", "label": "hypothetical"}},
        ["the kernel speedup was supplied by the caller"],
        "hypothetical",
    )


def model_impact(
    *,
    model_name: str | None = None,
    model_baseline_ms: float | None = None,
    optimized_fraction: float | None = None,
    experiment_id: int | None = None,
    strategy: str | None = None,
    kernel_speedup: float | None = None,
    request_volume: int | None = None,
    batch_size: int | None = None,
) -> dict:
    speedup, sources, measurements, limitations, speedup_basis = _speedup(
        experiment_id=experiment_id, strategy=strategy, kernel_speedup=kernel_speedup
    )
    missing = []
    if model_baseline_ms is None:
        missing.append("model_baseline_ms")
    elif not is_finite_number(model_baseline_ms) or model_baseline_ms <= 0:
        raise ImpactError("model_baseline_ms", "must be a positive finite number")
    if optimized_fraction is None:
        missing.append("optimized_fraction")
    elif not is_finite_number(optimized_fraction) or not 0 <= optimized_fraction <= 1:
        raise ImpactError("optimized_fraction", "must be a finite number between 0 and 1")
    if request_volume is not None and (
        isinstance(request_volume, bool) or not isinstance(request_volume, int) or request_volume < 1
    ):
        raise ImpactError("request_volume", "must be a positive integer")
    if batch_size is not None and (
        isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size < 1
    ):
        raise ImpactError("batch_size", "must be a positive integer")

    limitations.append(
        "FABLE stores no end-to-end model profiling; the model latency and optimized "
        "fraction are caller assumptions, so every model-level number is hypothetical"
    )

    if missing:
        result = {
            "kernel": {"evidence_category": "measured" if speedup_basis == "measured" else "hypothetical",
                       "kernel_speedup": speedup},
            "model": {
                "evidence_category": "unavailable",
                "missing_inputs": missing,
                "reason": "a model-level projection needs a model latency and an optimized fraction",
            },
        }
        return impact_result(
            kind="deployment",
            category="unavailable",
            model_version=MODEL_VERSIONS["deployment"],
            source_experiment_ids=sources,
            measurements=measurements,
            assumptions={
                "model_name": model_name,
                "model_baseline_ms": model_baseline_ms,
                "optimized_fraction": optimized_fraction,
                "request_volume": request_volume,
                "batch_size": batch_size,
            },
            result=result,
            unit="ms",
            limitations=limitations,
        )

    overall = overall_speedup(optimized_fraction, speedup)
    latency_after = model_baseline_ms / overall
    change_ms = latency_after - model_baseline_ms
    model = {
        "evidence_category": "hypothetical",
        "model_baseline_ms": model_baseline_ms,
        "optimized_fraction": optimized_fraction,
        "model_latency_after_ms": latency_after,
        "latency_change_ms": change_ms,
        "latency_change_pct": change_ms / model_baseline_ms * 100,
        "formula": FORMULAS["model_latency_after_ms"],
    }
    if request_volume is not None:
        model["request_volume"] = request_volume
        model["cumulative_change_ms"] = change_ms * request_volume
        model["throughput_ratio_if_throughput_bound"] = overall
    if batch_size is not None:
        model["batch_size"] = batch_size
        model["note"] = "latency figures describe one batch of the stated size"
    limitations.append(
        "throughput and latency do not scale inversely in real deployments; request "
        "volume arithmetic assumes a throughput-bound steady state"
    )

    return impact_result(
        kind="deployment",
        category="hypothetical",
        model_version=MODEL_VERSIONS["deployment"],
        source_experiment_ids=sources,
        measurements=measurements,
        assumptions={
            "model_name": model_name,
            "model_baseline_ms": model_baseline_ms,
            "optimized_fraction": optimized_fraction,
            "request_volume": request_volume,
            "batch_size": batch_size,
        },
        result={
            "kernel": {"evidence_category": "measured" if speedup_basis == "measured" else "hypothetical",
                       "kernel_speedup": speedup},
            "model": model,
        },
        unit="ms",
        limitations=limitations,
    )
