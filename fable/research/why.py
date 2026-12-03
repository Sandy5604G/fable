"""The read-only record behind the "Why it won or lost" page.

The page needs one experiment's verdict, its measured evidence, every cause
grouped by status, the counter-tests that have *not* been run, and the
reproducibility identifiers, without leaving the page. This module assembles
that from the Phase 3 explanation and the stored run; it computes nothing new
and writes nothing.
"""

from __future__ import annotations

from datetime import datetime, timezone

from fable import store
from fable.explanation import explain_experiment
from fable.research.index import build_index, has_anomaly

WHY_SCHEMA = "fable.research.why/1"
STATUS_ORDER = ("verified", "inferred", "suspected", "unknown")
CLASS_LABELS = {
    "candidate_faster": "Candidate faster",
    "candidate_slower": "Candidate slower",
    "parity": "Parity",
    "inconclusive": "Inconclusive",
}


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _entry(experiment_id: int) -> dict:
    for entry in build_index(with_explanations=False):
        if entry["experiment_id"] == experiment_id:
            return entry
    return {}


def _cause_summary(cause: dict) -> dict:
    counter_test = cause.get("counter_test")
    return {
        "cause_id": cause["cause_id"],
        "title": cause.get("title"),
        "claim": cause.get("claim"),
        "status": cause["status"],
        "subject_path": cause.get("subject_path"),
        "evidence": list(cause.get("evidence") or []),
        "calculation": cause.get("calculation"),
        "source": cause.get("source"),
        "limitations": list(cause.get("limitations") or []),
        "missing_evidence": list(cause.get("missing_evidence") or []),
        "counter_test": (
            {
                "kind": counter_test.get("kind"),
                "description": counter_test.get("description"),
                "status": "not_run",
                "executed": False,
            }
            if counter_test
            else None
        ),
    }


def why(experiment_id: int) -> dict:
    experiment_id = int(experiment_id)
    row = store.get_experiment(experiment_id)
    if row is None:
        raise LookupError(f"no experiment {experiment_id} in the store")
    record = explain_experiment(experiment_id)
    entry = _entry(experiment_id)
    verdict = record.get("verdict") or {}
    primary = verdict.get("primary_candidate")
    comparisons = record.get("comparisons") or []
    comparison = next((c for c in comparisons if c["candidate_path"] == primary), None)
    if comparison is None and comparisons:
        comparison = comparisons[0]
    strategy_row = next(
        (r for r in record.get("strategy_rows") or [] if r["path"] == (comparison or {}).get("candidate_path")),
        None,
    )

    causes = record.get("causes") or []
    grouped = {status: [] for status in STATUS_ORDER}
    for cause in causes:
        grouped.setdefault(cause["status"], []).append(_cause_summary(cause))
    counter_tests = [
        {
            "cause_id": c["cause_id"],
            "subject_path": c.get("subject_path"),
            "kind": (c.get("counter_test") or {}).get("kind"),
            "description": (c.get("counter_test") or {}).get("description"),
            "status": "not_run",
            "executed": False,
        }
        for c in causes
        if c.get("counter_test")
    ]

    steady = (strategy_row or {}).get("steady") or {}
    performance = {
        "candidate_strategy": (comparison or {}).get("candidate_path"),
        "baseline_median_ms": (comparison or {}).get("baseline_median_ms"),
        "candidate_median_ms": (comparison or {}).get("candidate_median_ms"),
        "ratio": (comparison or {}).get("ratio"),
        "comparison_class": (comparison or {}).get("class"),
        "samples_n": steady.get("n"),
        "p10_ms": steady.get("p10_ms"),
        "p90_ms": steady.get("p90_ms"),
        "correctness": (strategy_row or {}).get("correctness"),
        "correctness_status": (
            "unavailable"
            if not isinstance((strategy_row or {}).get("correctness"), dict)
            else ("pass" if (strategy_row or {})["correctness"].get("allclose") else "fail")
        ),
        "first_call_ms": (strategy_row or {}).get("first_call_ms"),
        "quality_warnings": list((record.get("data_quality") or {}).get("flags") or [])
        + (["baseline_suspect"] if has_anomaly(entry) else []),
    }

    environment = row.get("environment") or {}
    evidence = row.get("evidence") or []
    result = row.get("result") or {}
    workload = row.get("workload") or {}
    hashes = []
    for item in evidence:
        for kernel in item.get("kernels") or []:
            digest = kernel.get("source_sha256")
            if digest and digest not in hashes:
                hashes.append(digest)
    reproducibility = {
        "hardware_fingerprint": environment.get("hardware_fingerprint"),
        "installation_id": environment.get("installation_id"),
        "origin": row.get("origin") or "local",
        "source_archive": row.get("source_archive"),
        "gpu_name": environment.get("gpu_name"),
        "compute_capability": environment.get("compute_capability"),
        "driver_version": environment.get("driver_version"),
        "torch_version": environment.get("torch_version"),
        "triton_version": environment.get("triton_version"),
        "cuda_version": environment.get("cuda_version"),
        "kernel_source_sha256": hashes,
        "dims": dict(workload.get("dims") or {}),
        "dtype": workload.get("dtype"),
        "strategy": result.get("execution_strategy"),
        "config": dict(row.get("config") or {}),
        "evidence_schema_versions": sorted(
            {item.get("schema") for item in evidence if item.get("schema")}
        ),
        "created_at": row.get("created_at"),
    }

    class_name = (comparison or {}).get("class")
    headline = {
        "class": class_name,
        "label": CLASS_LABELS.get(class_name, "Inconclusive"),
        "text": verdict.get("text"),
        "ratio": (comparison or {}).get("ratio"),
        "candidate_strategy": (comparison or {}).get("candidate_path"),
    }

    return {
        "schema": WHY_SCHEMA,
        "generated_at": _now(),
        "experiment_id": experiment_id,
        "kernel": record.get("kernel"),
        "run_started_at": record.get("run_started_at"),
        "generation_mode": record.get("generation_mode"),
        "headline": headline,
        "performance": performance,
        "causes": grouped,
        "evidence_completeness": record.get("evidence_completeness") or {},
        "counter_tests": counter_tests,
        "reproducibility": reproducibility,
        "data_quality": {
            "flags": list((record.get("data_quality") or {}).get("flags") or []),
            "baseline_stability": (record.get("data_quality") or {}).get("baseline_stability"),
            "historical_record": bool((record.get("data_quality") or {}).get("historical_record")),
            "baseline_suspect": has_anomaly(entry),
        },
        "prediction_evaluations": entry.get("predictions") or [],
    }
