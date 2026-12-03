"""GPU Capacity Explorer.

Capacity numbers only exist under stated assumptions. The kernel demand per
request is arithmetic on measured latencies; the capacity estimate additionally
needs a GPU utilisation figure and a concurrency assumption supplied by the
caller. Without them the estimate is reported as unavailable, and the report
lists every factor the model does not cover.
"""

from __future__ import annotations

from fable.explanation.schema import is_finite_number
from fable.impact.model import ImpactError, impact_result
from fable.impact.schema import FORMULAS, MODEL_VERSIONS
from fable.impact.simulator import _latency_source

UNMODELLED = [
    "memory consumption and bandwidth contention",
    "other kernels and concurrent workloads sharing the device",
    "CPU bottlenecks and host-device transfers",
    "queueing and scheduling behaviour",
    "kernel launch overhead",
    "power and thermal limits",
]


def explore(
    *,
    experiment_id: int | None = None,
    strategy: str | None = None,
    baseline_ms: float | None = None,
    candidate_ms: float | None = None,
    utilization: float | None = None,
    concurrency=1,
    horizon_hours: float = 1.0,
) -> dict:
    if isinstance(concurrency, bool) or not isinstance(concurrency, int) or concurrency < 1:
        raise ImpactError("concurrency", "must be a positive integer")
    if not is_finite_number(horizon_hours) or horizon_hours <= 0:
        raise ImpactError("horizon_hours", "must be a positive finite number")
    (
        baseline,
        candidate,
        measurements,
        sources,
        limitations,
        _category,
        _measured,
    ) = _latency_source(
        experiment_id=experiment_id,
        strategy=strategy,
        baseline_ms=baseline_ms,
        candidate_ms=candidate_ms,
    )

    horizon_ms = horizon_hours * 3_600_000
    demand = {
        "evidence_category": "calculated",
        "baseline_ms_per_request": baseline,
        "candidate_ms_per_request": candidate,
        "requests_at_full_utilisation_before": horizon_ms / baseline,
        "requests_at_full_utilisation_after": horizon_ms / candidate,
        "note": "these are arithmetic bounds at 100% utilisation, not deployment throughput",
    }
    missing = []
    if utilization is None:
        missing.append("gpu_utilization")
    else:
        if not is_finite_number(utilization) or not 0 < utilization <= 1:
            raise ImpactError("utilization", "must be a finite number in (0, 1]")
    capacity = {
        "evidence_category": "unavailable" if missing else "estimated",
        "utilization": utilization,
        "concurrency": concurrency,
        "horizon_hours": horizon_hours,
        "formula": FORMULAS["capacity_requests_per_hour"],
    }
    if missing:
        capacity["missing_inputs"] = missing
        capacity["reason"] = "a capacity estimate needs an explicit utilisation figure; none was supplied"
        category = "unavailable"
    else:
        before = horizon_ms * utilization * concurrency / baseline
        after = horizon_ms * utilization * concurrency / candidate
        capacity.update(
            {
                "requests_per_hour_before": before,
                "requests_per_hour_after": after,
                "modelled_capacity_gain_ratio": after / before,
                "label": "modelled under the stated assumptions, not measured",
            }
        )
        category = "estimated"
        limitations.append(
            "the capacity gain equals the kernel speedup by construction of this model; "
            "it is not evidence that a deployment gained that capacity"
        )
    limitations += [
        f"the model does not account for: {item}" for item in UNMODELLED
    ]
    limitations.append(
        "concurrency is treated as throughput multiplier; real concurrency is limited "
        "by memory and scheduling and is not verified here"
    )

    return impact_result(
        kind="capacity",
        category=category,
        model_version=MODEL_VERSIONS["capacity"],
        source_experiment_ids=sources,
        measurements=measurements,
        assumptions={
            "utilization": utilization,
            "concurrency": concurrency,
            "horizon_hours": horizon_hours,
        },
        result={"kernel_demand": demand, "capacity": capacity},
        unit="requests/hour",
        limitations=limitations,
    )
