"""Constants for the Phase 6 impact layer.

Every impact number is labelled with how it was produced. The five categories
are deliberately separate: a measured kernel latency and a hypothetical
capacity projection must never look alike, even when the arithmetic connecting
them is trivial.
"""

from __future__ import annotations

IMPACT_SCHEMA = "fable.impact.result/1"
REPORT_SCHEMA = "fable.impact.report/1"

EVIDENCE_CATEGORIES = (
    "measured",
    "calculated",
    "estimated",
    "hypothetical",
    "unavailable",
)

MODEL_VERSIONS = {
    "simulator": "impact-simulator/1",
    "amdahl": "impact-amdahl/1",
    "capacity": "impact-capacity/1",
    "deployment": "impact-deployment/1",
    "tradeoff": "impact-tradeoff/1",
}

FORMULAS = {
    "latency_delta_ms": "baseline_ms - candidate_ms",
    "latency_change_pct": "(candidate_ms - baseline_ms) / baseline_ms * 100",
    "total_ms": "latency_ms * executions_per_request * requests",
    "saved_ms": "before_total_ms - after_total_ms",
    "amdahl_overall_speedup": "1 / ((1 - p) + p / s)",
    "amdahl_improvement_pct": "(overall_speedup - 1) * 100",
    "capacity_requests_per_hour": "horizon_ms * utilization * concurrency / kernel_ms",
    "model_latency_after_ms": "model_baseline_ms / overall_speedup",
}

AMDAHL_ASSUMPTIONS = [
    "the optimized fraction p is constant before and after the change",
    "the remaining workload is unaffected and runs at the same speed",
    "the workload is fixed: the result is a speedup, not a throughput claim",
    "overlap, queueing and launch overheads are not modelled",
]
