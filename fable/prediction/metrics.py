"""Traceable prediction performance metrics.

Every aggregate below carries the prediction ids that produced it. Only
pre-run, scorable predictions enter directional accuracy; post-hoc,
timing-unverified, uncertain, inconclusive and correctness-failed evaluations
are counted as exclusions instead of inflating the score.

The report refuses to call a handful of predictions an accuracy result: below
``MIN_DIRECTIONAL_FOR_REPORT`` scored predictions the status is
``insufficient_sample`` and the note says so.
"""

from __future__ import annotations

from datetime import datetime, timezone

from fable import store
from fable.prediction.schema import (
    METRICS_SCHEMA,
    MIN_DIRECTIONAL_FOR_REPORT,
    PREDICTION_MODEL_VERSION,
)


def _accuracy(matches: int, n: int) -> float | None:
    return (matches / n) if n else None


def _group(rows: list[dict], key) -> dict:
    groups: dict = {}
    for row in rows:
        name = key(row)
        bucket = groups.setdefault(name, {"n": 0, "matches": 0, "prediction_ids": []})
        bucket["n"] += 1
        bucket["matches"] += 1 if row["agreement"] == "match" else 0
        bucket["prediction_ids"].append(row["prediction_id"])
    return {
        str(name): {
            "n": bucket["n"],
            "matches": bucket["matches"],
            "accuracy": _accuracy(bucket["matches"], bucket["n"]),
            "prediction_ids": bucket["prediction_ids"],
        }
        for name, bucket in groups.items()
    }


def prediction_metrics() -> dict:
    registrations = store.list_predictions()
    evaluations = {item["prediction_id"]: item for item in store.list_evaluations()}

    rows = []
    for record in registrations:
        registration = record["registration"] or {}
        prediction = registration.get("prediction") or {}
        context = registration.get("context") or {}
        evaluation = evaluations.get(prediction.get("prediction_id"))
        rows.append(
            {
                "prediction_id": prediction.get("prediction_id"),
                "method": context.get("method"),
                "historical_label": bool(context.get("historical_label")),
                "target": prediction.get("target") or {},
                "confidence": prediction.get("confidence"),
                "predicted_direction": prediction.get("predicted_direction"),
                "evaluation": evaluation,
                "temporal": (evaluation or {}).get("temporal_classification"),
                "excluded_reason": (evaluation or {}).get("excluded_reason"),
                "agreement": ((evaluation or {}).get("direction") or {}).get("agreement"),
            }
        )

    evaluated = [row for row in rows if row["evaluation"] is not None]
    pre_run = [row for row in evaluated if row["temporal"] == "pre_run"]
    scorable = [row for row in pre_run if row["excluded_reason"] is None]
    post_hoc = [row for row in evaluated if row["temporal"] == "post_hoc"]
    timing_unverified = [row for row in evaluated if row["temporal"] == "timing_unverified"]

    matches = sum(1 for row in scorable if row["agreement"] == "match")
    directional_ids = [row["prediction_id"] for row in scorable]

    magnitudes = [
        row["evaluation"]["magnitude"]["ratio_error"]
        for row in evaluated
        if (row["evaluation"].get("magnitude") or {}).get("evaluated")
    ]
    mechanism_entries = [
        (row["prediction_id"], item)
        for row in evaluated
        for item in (row["evaluation"].get("mechanisms") or [])
        if item.get("supported") is not None
    ]
    supported_mechanisms = [item for _, item in mechanism_entries if item["supported"]]

    calibration = {}
    for level in ("high", "medium", "low"):
        bucket = [row for row in scorable if row["confidence"] == level]
        hits = sum(1 for row in bucket if row["agreement"] == "match")
        calibration[level] = {
            "n": len(bucket),
            "matches": hits,
            "accuracy": _accuracy(hits, len(bucket)),
            "prediction_ids": [row["prediction_id"] for row in bucket],
        }

    exclusions = {}
    for reason in (
        "post_hoc", "timing_unverified", "uncertain_prediction",
        "inconclusive_actual", "correctness_failed",
    ):
        ids = [row["prediction_id"] for row in evaluated if row["excluded_reason"] == reason]
        exclusions[reason] = {"n": len(ids), "prediction_ids": ids}

    accuracy = _accuracy(matches, len(scorable))
    if len(scorable) < MIN_DIRECTIONAL_FOR_REPORT:
        reliability = {
            "status": "insufficient_sample",
            "note": (
                f"{len(scorable)} scored pre-run prediction(s); at least "
                f"{MIN_DIRECTIONAL_FOR_REPORT} are needed before any accuracy figure is "
                "treated as a performance claim."
            ),
        }
    else:
        reliability = {
            "status": "preliminary",
            "note": (
                f"{len(scorable)} scored pre-run prediction(s) on one installation set; "
                "report as preliminary until other hardware and workloads contribute."
            ),
        }

    return {
        "schema": METRICS_SCHEMA,
        "model_version": PREDICTION_MODEL_VERSION,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "sample": {
            "registered": len(rows),
            "historical_label": sum(1 for row in rows if row["historical_label"]),
            "evaluated": len(evaluated),
            "unevaluated": len(rows) - len(evaluated),
            "pre_run": len(pre_run),
            "post_hoc": len(post_hoc),
            "timing_unverified": len(timing_unverified),
        },
        "direction": {
            "scored": len(scorable),
            "matches": matches,
            "accuracy": accuracy,
            "prediction_ids": directional_ids,
            "abstentions": [
                row["prediction_id"] for row in evaluated
                if row["predicted_direction"] == "uncertain"
            ],
        },
        "magnitude": {
            "n": len(magnitudes),
            "mean_abs_ratio_error": (sum(magnitudes) / len(magnitudes)) if magnitudes else None,
            "max_abs_ratio_error": max(magnitudes) if magnitudes else None,
            "prediction_ids": [
                row["prediction_id"] for row in evaluated
                if (row["evaluation"].get("magnitude") or {}).get("evaluated")
            ],
        },
        "mechanisms": {
            "evaluated": len(mechanism_entries),
            "supported": len(supported_mechanisms),
            "rate": _accuracy(len(supported_mechanisms), len(mechanism_entries)),
            "prediction_ids": sorted({pid for pid, _ in mechanism_entries}),
        },
        "calibration": calibration,
        "exclusions": exclusions,
        "breakdowns": {
            "by_strategy": _group(scorable, lambda row: (row["target"] or {}).get("strategy")),
            "by_method": _group(scorable, lambda row: row["method"]),
            "by_hardware": _group(
                scorable,
                lambda row: (row["target"] or {}).get("hardware_fingerprint") or "unknown",
            ),
        },
        "reliability": reliability,
    }
