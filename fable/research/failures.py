"""Failure Library: unsuccessful and inconclusive experiments stay research data.

Classification reads recorded facts only. A category is attached when the store
supports it; a category with no supporting evidence is not guessed. Every
suggested counter-test is reported as not executed, because none has been.
"""

from __future__ import annotations

from fable.research.index import has_anomaly

FAILURES_SCHEMA = "fable.research.failures/1"
CATEGORIES = (
    "candidate_slower",
    "correctness_failure",
    "compilation_failure",
    "resource_limitation",
    "unsupported_workload",
    "insufficient_samples",
    "baseline_anomaly",
    "missing_hardware_evidence",
    "prediction_mismatch",
    "inconclusive_explanation",
)
MIN_SAMPLES = 10
# Data-quality gaps explain a failure but do not by themselves make an otherwise
# successful run a failure record.
_QUALITY_ONLY = {"missing_hardware_evidence"}


def _counter_test(entry: dict) -> dict | None:
    explanation = entry.get("explanation") or {}
    for item in explanation.get("counter_tests") or []:
        if item.get("counter_test"):
            return {"cause_id": item.get("cause_id"), "counter_test": item.get("counter_test")}
    return None


def categories_for(entry: dict) -> list[str]:
    performance = entry.get("performance") or {}
    correctness = entry.get("correctness") or {}
    explanation = entry.get("explanation") or {}
    hardware = entry.get("hardware") or {}
    found = []
    if has_anomaly(entry):
        found.append("baseline_anomaly")
    if correctness.get("status") == "fail":
        found.append("correctness_failure")
    if performance.get("executed") is False and performance.get("candidate_median_ms") is None:
        found.append("compilation_failure")
    if performance.get("candidate_median_ms") is None and performance.get("executed") is not False:
        found.append("unsupported_workload")
    ratio = performance.get("ratio")
    comparison_class = explanation.get("comparison_class") if explanation.get("available") else None
    if comparison_class == "candidate_slower":
        found.append("candidate_slower")
    elif comparison_class is None and ratio is not None and ratio < 1:
        # No Phase 3 comparison exists (e.g. the record cannot be explained), so
        # the stored ratio is the only recorded evidence of a slowdown.
        found.append("candidate_slower")
    samples = performance.get("samples_n")
    if isinstance(samples, int) and samples < MIN_SAMPLES:
        found.append("insufficient_samples")
    if not hardware.get("hardware_fingerprint"):
        found.append("missing_hardware_evidence")
    if any(item.get("agreement") == "mismatch" for item in entry.get("predictions") or []):
        found.append("prediction_mismatch")
    if explanation.get("available") and explanation.get("verdict") == "inconclusive":
        found.append("inconclusive_explanation")
    return found


def failure_record(entry: dict) -> dict | None:
    categories = categories_for(entry)
    if not categories or set(categories) <= _QUALITY_ONLY:
        return None
    performance = entry.get("performance") or {}
    explanation = entry.get("explanation") or {}
    return {
        "schema": FAILURES_SCHEMA,
        "experiment_id": entry["experiment_id"],
        "categories": categories,
        "observed": {
            "baseline_median_ms": performance.get("baseline_median_ms"),
            "candidate_median_ms": performance.get("candidate_median_ms"),
            "ratio": performance.get("ratio"),
            "correctness": (entry.get("correctness") or {}).get("status"),
            "executed": performance.get("executed"),
            "quality_flags": entry.get("flag_codes"),
            "hardware_fingerprint": (entry.get("hardware") or {}).get("hardware_fingerprint"),
        },
        "supporting_evidence": {
            "explanation_available": bool(explanation.get("available")),
            "explanation_verdict": explanation.get("verdict"),
            "comparison_class": explanation.get("comparison_class"),
            "cause_statuses": {
                f"{c['cause_id']}@{c['subject_path']}": c["status"]
                for c in explanation.get("causes") or []
            },
            "evidence_rows": entry.get("evidence_rows"),
        },
        "missing_evidence": entry.get("missing_evidence") or [],
        "suggested_counter_test": _counter_test(entry),
        "counter_test_executed": False,
    }


def catalogue(entries: list[dict]) -> dict:
    records = [record for record in (failure_record(entry) for entry in entries) if record]
    counts: dict[str, list[int]] = {}
    for record in records:
        for category in record["categories"]:
            counts.setdefault(category, []).append(record["experiment_id"])
    return {
        "schema": FAILURES_SCHEMA,
        "n": len(records),
        "records": records,
        "by_category": {name: sorted(ids) for name, ids in sorted(counts.items())},
    }
