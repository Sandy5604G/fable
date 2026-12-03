"""Workload Impact Simulator: cumulative kernel time for a stated workload.

The kernel latencies come from a stored experiment (or are supplied by the
caller and labelled hypothetical). Everything downstream is multiplication:
latency difference, percentage change, cumulative execution time before and
after, and the time saved or added. The workload-level effect appears only
when the caller states the optimized fraction; otherwise it is reported as
unavailable rather than filled with a default.
"""

from __future__ import annotations

from fable.explanation.schema import is_finite_number
from fable.impact.amdahl import overall_speedup
from fable.impact.evidence import facts
from fable.impact.model import ImpactError, impact_result
from fable.impact.schema import FORMULAS, MODEL_VERSIONS


def _positive_int(name: str, value) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ImpactError(name, "must be a positive integer")
    return value


def _latency_source(*, experiment_id, strategy, baseline_ms, candidate_ms):
    if experiment_id is not None:
        if baseline_ms is not None or candidate_ms is not None:
            raise ImpactError(
                "experiment_id",
                "name either an experiment or explicit latencies, not both",
            )
        measured = facts(int(experiment_id), strategy)
        return (
            measured["baseline_median_ms"],
            measured["candidate_median_ms"],
            measured["source_measurements"],
            [int(experiment_id)],
            list(measured["limitations"]),
            "calculated",
            measured,
        )
    if baseline_ms is None or candidate_ms is None:
        raise ImpactError(
            "baseline_ms",
            "an experiment id or both baseline and candidate latencies are required",
        )
    for name, value in (("baseline_ms", baseline_ms), ("candidate_ms", candidate_ms)):
        if not is_finite_number(value) or value <= 0:
            raise ImpactError(name, "must be a positive finite number")
    measurements = {
        "baseline_ms": {"field": "caller-supplied", "label": "hypothetical"},
        "candidate_ms": {"field": "caller-supplied", "label": "hypothetical"},
    }
    return (
        float(baseline_ms),
        float(candidate_ms),
        measurements,
        [],
        ["the latencies were supplied by the caller; they are not traced to a stored run"],
        "hypothetical",
        None,
    )


def simulate(
    *,
    experiment_id: int | None = None,
    strategy: str | None = None,
    baseline_ms: float | None = None,
    candidate_ms: float | None = None,
    executions_per_request=1,
    requests=1,
    optimized_fraction: float | None = None,
) -> dict:
    """Cumulative kernel execution time for a workload scenario."""
    executions_per_request = _positive_int("executions_per_request", executions_per_request)
    requests = _positive_int("requests", requests)
    (
        baseline,
        candidate,
        measurements,
        sources,
        limitations,
        category,
        measured,
    ) = _latency_source(
        experiment_id=experiment_id,
        strategy=strategy,
        baseline_ms=baseline_ms,
        candidate_ms=candidate_ms,
    )
    ratio = baseline / candidate
    total_executions = executions_per_request * requests
    before_total_ms = baseline * total_executions
    after_total_ms = candidate * total_executions
    saved_ms = before_total_ms - after_total_ms

    if optimized_fraction is not None:
        if not is_finite_number(optimized_fraction) or not 0 <= optimized_fraction <= 1:
            raise ImpactError("optimized_fraction", "must be a finite number between 0 and 1")
        speedup = overall_speedup(optimized_fraction, ratio)
        workload_impact = {
            "evidence_category": "estimated",
            "optimized_fraction": optimized_fraction,
            "overall_speedup": speedup,
            "overall_improvement_pct": (speedup - 1) * 100,
            "label": "theoretical",
        }
        limitations.append(
            "the workload-level effect is estimated from an assumed optimized fraction; "
            "it is not a measured deployment result"
        )
    else:
        workload_impact = {
            "evidence_category": "unavailable",
            "reason": "no optimized fraction was supplied; workload-level effect cannot be calculated",
        }
        limitations.append(
            "workload-level effect is unavailable because the optimized fraction is unknown"
        )

    limitations.append(
        "cumulative time is aggregate kernel time, not wall-clock time: concurrency, "
        "utilisation and other operations determine when a deployment actually finishes"
    )
    if measured is not None and measured.get("hardware", {}).get("hardware_fingerprint") is None:
        limitations.append("the source run has no hardware fingerprint; the result describes this installation only")

    result = {
        "baseline_ms": baseline,
        "candidate_ms": candidate,
        "kernel_speedup": ratio,
        "latency_delta_ms": baseline - candidate,
        "latency_change_pct": (candidate - baseline) / baseline * 100,
        "regression": candidate > baseline,
        "executions_per_request": executions_per_request,
        "requests": requests,
        "total_executions": total_executions,
        "before_total_ms": before_total_ms,
        "after_total_ms": after_total_ms,
        "saved_ms": saved_ms,
        "saved_hours": saved_ms / 3_600_000,
        "added_ms": max(0.0, -saved_ms),
        "workload_impact": workload_impact,
        "formulas": {key: FORMULAS[key] for key in ("latency_delta_ms", "latency_change_pct", "total_ms", "saved_ms")},
    }
    return impact_result(
        kind="workload_simulation",
        category=category,
        model_version=MODEL_VERSIONS["simulator"],
        source_experiment_ids=sources,
        measurements=measurements,
        assumptions={
            "executions_per_request": executions_per_request,
            "requests": requests,
            "optimized_fraction": optimized_fraction,
        },
        result=result,
        unit="ms",
        limitations=limitations,
    )
