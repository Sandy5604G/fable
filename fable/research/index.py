"""Phase 5: a read-only research layer over Phases 1-4.

Nothing here writes to the store. The index is derived on demand from the
experiment rows, their evidence, the Phase 3 explanations and the Phase 4
predictions, so experiments remain the single source of truth. Every value is
labelled ``measured``, ``derived`` or ``unavailable`` so a missing observation
is shown as missing rather than omitted.
"""

from __future__ import annotations

import math
from datetime import datetime, timezone

from fable import store
from fable.explanation import ExplanationError, explain_experiment

ATLAS_SCHEMA = "fable.research.atlas/1"
STRATEGY_PATH = {"single_kernel": "fused_single", "block_pipeline": "block_pipeline"}
CANDIDATE_PATHS = ("fused_single", "block_pipeline")
ANOMALY_FLAG = "baseline_suspect"


def _finite(value) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    number = float(value)
    return number if math.isfinite(number) else None


def _label(value, kind: str) -> str:
    return kind if value is not None else "unavailable"


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _hardware(environment: dict) -> dict:
    environment = environment or {}
    return {
        "gpu_name": environment.get("gpu_name"),
        "gpu_vendor": environment.get("gpu_vendor"),
        "compute_capability": environment.get("compute_capability"),
        "driver_version": environment.get("driver_version"),
        "gpu_multiprocessor_count": environment.get("gpu_multiprocessor_count"),
        "cuda_available": environment.get("cuda_available"),
        "hardware_fingerprint": environment.get("hardware_fingerprint"),
        "installation_id": environment.get("installation_id"),
    }


def _samples(row: dict, path: str | None) -> int | None:
    if path is None:
        return None
    for item in row.get("evidence") or []:
        if item.get("path") == path:
            value = (item.get("steady_state") or {}).get("samples_n")
            return value if isinstance(value, int) and not isinstance(value, bool) else None
    return None


def _performance(row: dict) -> dict:
    result = row.get("result") or {}
    baseline = _finite(result.get("baseline_median_ms"))
    strategies = result.get("strategies") if isinstance(result.get("strategies"), dict) else {}
    executed = result.get("execution_strategy")
    candidate_strategy = executed if executed in strategies else None
    candidate = _finite(strategies.get(candidate_strategy)) if candidate_strategy else None
    block = _finite(strategies.get("block_pipeline"))
    single = _finite(strategies.get("single_kernel"))
    ratio = baseline / candidate if baseline and candidate and candidate > 0 else None
    first_call = _finite(result.get("first_call_ms"))
    if first_call is None:
        first_call = _finite(result.get("compile_time_ms"))
    timing = result.get("timing") if isinstance(result.get("timing"), dict) else {}
    path = STRATEGY_PATH.get(candidate_strategy) if candidate_strategy else None
    return {
        "baseline_median_ms": baseline,
        "candidate_median_ms": candidate,
        "candidate_strategy": path,
        "executed_strategy": executed,
        "executed": bool(result.get("executed")) if "executed" in result else None,
        "ratio": ratio,
        "block_median_ms": block,
        "single_median_ms": single,
        "first_call_ms": first_call,
        "samples_n": _samples(row, path),
        "timing_note": timing.get("compile_time_ms_semantics"),
    }


def _correctness(row: dict) -> dict:
    raw = row.get("correctness") or {}
    allclose = raw.get("allclose")
    status = "unavailable" if not isinstance(allclose, bool) else ("pass" if allclose else "fail")
    return {"allclose": allclose if isinstance(allclose, bool) else None, "status": status, "raw": dict(raw)}


def _explanation(experiment_id: int, kind: str, path: str | None = None) -> dict:
    if kind != "optimize":
        return {"available": False, "reason": f"explanations are defined for optimize experiments, not {kind!r}"}
    try:
        record = explain_experiment(experiment_id)
    except ExplanationError as exc:
        return {"available": False, "reason": str(exc)}
    causes = [
        {"cause_id": c["cause_id"], "subject_path": c["subject_path"], "status": c["status"]}
        for c in record.get("causes") or []
    ]
    comparisons = record.get("comparisons") or []
    comparison = next((c for c in comparisons if c["candidate_path"] == path), None)
    if comparison is None:
        comparison = next((c for c in comparisons if c["candidate_path"] == "fused_single"), None)
    return {
        "available": True,
        "verdict": (record.get("verdict") or {}).get("class"),
        "verdict_text": (record.get("verdict") or {}).get("text"),
        "comparison_class": comparison.get("class") if comparison else None,
        "ratio": comparison.get("ratio") if comparison else None,
        "causes": causes,
        "omitted_causes": [
            {"cause_id": o["cause_id"], "subject_path": o["subject_path"]}
            for o in record.get("omitted_causes") or []
        ],
        "counter_tests": [
            {"cause_id": c["cause_id"], "counter_test": c.get("counter_test")}
            for c in record.get("causes") or []
            if c.get("counter_test")
        ],
        "generated_at": record.get("generated_at"),
    }


def _predictions_by_experiment() -> dict[int, list[dict]]:
    registrations = {r["prediction_id"]: r for r in store.list_predictions(limit=100000)}
    grouped: dict[int, list[dict]] = {}
    for evaluation in store.list_evaluations(limit=100000):
        registration = registrations.get(evaluation.get("prediction_id"))
        if registration is None:
            continue
        prediction = (registration["registration"] or {}).get("prediction") or {}
        context = (registration["registration"] or {}).get("context") or {}
        grouped.setdefault(int(evaluation["experiment_id"]), []).append(
            {
                "prediction_id": evaluation.get("prediction_id"),
                "method": context.get("method"),
                "predicted_direction": prediction.get("predicted_direction"),
                "prediction_hash": prediction.get("hash"),
                "temporal": evaluation.get("temporal_classification"),
                "excluded_reason": evaluation.get("excluded_reason"),
                "agreement": (evaluation.get("direction") or {}).get("agreement"),
                "confidence": prediction.get("confidence"),
            }
        )
    return grouped


def _entry(row: dict, predictions: dict[int, list[dict]], *, with_explanations: bool) -> dict:
    workload = row.get("workload") or {}
    dims = workload.get("dims") or {}
    environment = row.get("environment") or {}
    performance = _performance(row)
    correctness = _correctness(row)
    explanation = (
        _explanation(row["id"], row.get("kind"), performance.get("candidate_strategy"))
        if with_explanations
        else {"available": None, "reason": "explanations were not requested for this index"}
    )
    flags = [f for f in (row.get("quality_flags") or []) if isinstance(f, dict)]
    flag_codes = [f.get("code") for f in flags if f.get("code")]
    missing = []
    if explanation.get("available"):
        missing = [c["cause_id"] for c in explanation["causes"] if c["status"] == "unknown"]
    return {
        "experiment_id": row["id"],
        "created_at": row["created_at"],
        "kind": row.get("kind"),
        "kernel": row.get("kernel"),
        "origin": row.get("origin") or "local",
        "source_archive": row.get("source_archive"),
        "workload": workload,
        "dims": {axis: dims.get(axis) for axis in ("M", "K", "H", "N")},
        "dtype": workload.get("dtype"),
        "activation": workload.get("activation"),
        "gated": workload.get("gated"),
        "config": row.get("config") or {},
        "environment": environment,
        "hardware": _hardware(environment),
        "quality_flags": flags,
        "flag_codes": flag_codes,
        "performance": performance,
        "correctness": correctness,
        "explanation": explanation,
        "predictions": predictions.get(row["id"], []),
        "missing_evidence": missing,
        "evidence_rows": None,
        "labels": {
            "baseline_median_ms": _label(performance["baseline_median_ms"], "measured"),
            "candidate_median_ms": _label(performance["candidate_median_ms"], "measured"),
            "ratio": _label(performance["ratio"], "derived"),
            "hardware_fingerprint": "measured" if environment.get("hardware_fingerprint") else "unavailable",
            "first_call_ms": _label(performance["first_call_ms"], "measured"),
            "correctness": correctness["status"],
            "explanation": "derived" if explanation.get("available") else "unavailable",
        },
    }


def build_index(*, with_explanations: bool = True, limit: int = 100000) -> list[dict]:
    """Read every stored experiment into one labelled research entry."""
    predictions = _predictions_by_experiment()
    entries = []
    for row in store.list_experiments(limit=limit):
        full = store.get_experiment(row["id"]) or row
        entry = _entry(full, predictions, with_explanations=with_explanations)
        entry["evidence_rows"] = len(full.get("evidence") or [])
        entries.append(entry)
    entries.sort(key=lambda item: item["experiment_id"])
    return entries


def has_anomaly(entry: dict) -> bool:
    return ANOMALY_FLAG in entry.get("flag_codes", [])


def comparable(entry: dict) -> bool:
    """An experiment whose steady-state comparison can enter aggregates."""
    performance = entry.get("performance") or {}
    return (
        performance.get("baseline_median_ms") is not None
        and performance.get("candidate_median_ms") is not None
        and not has_anomaly(entry)
    )


def exclusion_summary(entries: list[dict]) -> dict:
    """Why experiments stay out of default aggregates, with their ids."""
    flagged = [e["experiment_id"] for e in entries if has_anomaly(e)]
    unmeasured = [
        e["experiment_id"]
        for e in entries
        if not has_anomaly(e)
        and (e.get("performance") or {}).get("baseline_median_ms") is None
    ]
    return {
        "baseline_suspect": {"n": len(flagged), "experiment_ids": flagged},
        "no_baseline": {"n": len(unmeasured), "experiment_ids": unmeasured},
    }

