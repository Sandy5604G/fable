"""Optimization Trade-off Analyzer.

Latency alone is not the answer to "which strategy should be used". This module
puts the measured facts side by side (steady-state latency, dispersion, sample
counts, first call including compilation, correctness, compiled resource
metadata) and separates them from analytical estimates (tensor footprint) and
from metrics FABLE simply does not collect (memory bandwidth, power, energy).
"""

from __future__ import annotations

import math

from fable import store
from fable.impact.evidence import PATHS, STRATEGY_NAMES
from fable.impact.model import ImpactError, impact_result
from fable.impact.schema import MODEL_VERSIONS

DTYPE_BYTES = {
    "float64": 8, "float32": 4, "float16": 2, "bfloat16": 2,
    "int64": 8, "int32": 4, "int16": 2, "int8": 1, "bool": 1,
}


def _finite(value) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    number = float(value)
    return number if math.isfinite(number) else None


def _evidence_row(row: dict, path: str) -> dict:
    for item in row.get("evidence") or []:
        if item.get("path") == path:
            return item
    return {}


def _resource(evidence: dict) -> dict:
    kernels = evidence.get("kernels") or []
    if not kernels:
        return {"evidence_category": "unavailable", "reason": "no compiled variants were recorded"}
    kernel = kernels[0]
    metadata = kernel.get("metadata") or {}
    return {
        "evidence_category": "measured",
        "n_regs": metadata.get("n_regs"),
        "n_spills": metadata.get("n_spills"),
        "shared_memory_bytes": metadata.get("shared_memory_bytes"),
        "metadata_source": kernel.get("metadata_source"),
        "config_correspondence": kernel.get("config_correspondence"),
        "note": "compiled-variant metadata; correspondence to the timed configuration is unverified",
    }


def analyze(experiment_id: int) -> dict:
    row = store.get_experiment(int(experiment_id))
    if row is None:
        raise ImpactError("experiment_id", f"no experiment {experiment_id} in the store")
    result = row.get("result") or {}
    baseline = _finite(result.get("baseline_median_ms"))
    if baseline is None:
        raise ImpactError("experiment_id", f"experiment {experiment_id} stores no measured baseline")
    strategies = result.get("strategies") if isinstance(result.get("strategies"), dict) else {}
    measured = [(name, _finite(value)) for name, value in strategies.items()]
    measured = [(name, value) for name, value in measured if value is not None]
    if not measured:
        raise ImpactError("experiment_id", f"experiment {experiment_id} measured no candidate strategy")

    workload = row.get("workload") or {}
    dims = workload.get("dims") or {}
    dtype = workload.get("dtype")
    element_bytes = DTYPE_BYTES.get(dtype)
    m, k, h, n = (dims.get(axis) for axis in ("M", "K", "H", "N"))
    footprint = None
    if element_bytes and all(isinstance(v, int) and v > 0 for v in (m, k, h, n)):
        footprint = {
            "evidence_category": "calculated",
            "dtype": dtype,
            "bytes_per_element": element_bytes,
            "activation_footprint_bytes": (m * k + m * h + m * n) * element_bytes,
            "hidden_tensor_bytes": m * h * element_bytes,
            "note": "tensor sizes, not traffic: how often a tensor is written or read is not measured",
        }

    per_strategy = {}
    for name, median in measured:
        if name not in STRATEGY_NAMES:
            continue
        evidence = _evidence_row(row, PATHS[name])
        steady = evidence.get("steady_state") or {}
        correctness = evidence.get("correctness") or {}
        samples_n = steady.get("samples_n")
        samples_n = samples_n if isinstance(samples_n, int) and not isinstance(samples_n, bool) else None
        p10, p90 = _finite(steady.get("p10_ms")), _finite(steady.get("p90_ms"))
        per_strategy[name] = {
            "median_ms": median,
            "ratio_vs_baseline": baseline / median,
            "regression": median > baseline,
            "samples_n": samples_n,
            "p10_ms": p10,
            "p90_ms": p90,
            "spread_pct": ((p90 - p10) / median * 100) if p10 is not None and p90 is not None else None,
            "correctness": {
                "evidence_category": "measured" if isinstance(correctness.get("allclose"), bool) else "unavailable",
                "allclose": correctness.get("allclose") if isinstance(correctness.get("allclose"), bool) else None,
                "max_abs_error": correctness.get("max_abs_error"),
            },
            "resources": _resource(evidence),
            "materialises_hidden_tensor": name == "block_pipeline",
        }

    first_call = _finite(result.get("first_call_ms")) or _finite(result.get("compile_time_ms"))
    tradeoffs = {
        "evidence_category": "unavailable",
        "reason": (
            "FABLE records no memory-traffic, bandwidth, power or energy measurements; "
            "a difference in memory cost cannot be quantified from the stored data"
        ),
        "unavailable_metrics": ["memory_traffic", "memory_bandwidth", "power", "energy"],
        "structural_note": (
            "block pipeline materialises the hidden tensor while the single kernel "
            "recomputes it per tile; the direction of the traffic difference follows "
            "from the code, but its size is unmeasured"
        ),
    }
    questions = {
        "is_faster_also_more_memory_intensive": {
            "answer": "unavailable",
            "reason": "tensor sizes are calculable but actual traffic is not recorded",
        },
        "does_speedup_cost_more_compilation": {
            "answer": "unavailable" if first_call is None else "measured_first_call_only",
            "first_call_ms": first_call,
            "reason": "the run stores one aggregate first call; per-strategy compilation is not separated",
        },
        "is_the_candidate_correct": {
            name: entry["correctness"]["allclose"] for name, entry in per_strategy.items()
        },
        "is_the_result_stable": {
            name: {
                "samples_n": entry["samples_n"],
                "spread_pct": entry["spread_pct"],
            }
            for name, entry in per_strategy.items()
        },
    }

    return impact_result(
        kind="tradeoff",
        category="calculated",
        model_version=MODEL_VERSIONS["tradeoff"],
        source_experiment_ids=[int(experiment_id)],
        measurements={
            "baseline_median_ms": {
                "experiment_id": int(experiment_id),
                "field": "result.baseline_median_ms",
                "label": "measured",
            },
            "strategy_medians": {
                "experiment_id": int(experiment_id),
                "field": "result.strategies",
                "label": "measured",
            },
        },
        assumptions={"dims": dict(dims), "dtype": dtype},
        result={
            "baseline_ms": baseline,
            "strategies": per_strategy,
            "tensor_footprint": footprint if footprint else {"evidence_category": "unavailable",
                                                             "reason": "dims or dtype were not recorded"},
            "tradeoffs": tradeoffs,
            "questions": questions,
        },
        unit="ms",
        limitations=[
            "resource metadata comes from the last compiled variant and is not matched to the timed configuration",
            "the run provides one first-call figure, so per-strategy compilation cost is unknown",
        ],
    )
