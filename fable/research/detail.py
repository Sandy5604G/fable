"""One experiment as a complete, traceable research record.

The record is assembled from the Atlas entry; nothing is invented. Sections the
store cannot support say so, and the reproducibility section reports how many
comparable runs exist instead of claiming an experiment was reproduced.
"""

from __future__ import annotations

from fable import store
from fable.research.index import build_index

DETAIL_SCHEMA = "fable.research.detail/1"


def _reproducibility(entry: dict, entries: list[dict]) -> dict:
    key = (
        entry.get("kernel"),
        tuple((entry.get("dims") or {}).get(axis) for axis in ("M", "K", "H", "N")),
        entry.get("dtype"),
        tuple(sorted((entry.get("config") or {}).items())),
        (entry.get("hardware") or {}).get("hardware_fingerprint"),
    )
    peers = [
        other["experiment_id"]
        for other in entries
        if other["experiment_id"] != entry["experiment_id"]
        and (
            other.get("kernel"),
            tuple((other.get("dims") or {}).get(axis) for axis in ("M", "K", "H", "N")),
            other.get("dtype"),
            tuple(sorted((other.get("config") or {}).items())),
            (other.get("hardware") or {}).get("hardware_fingerprint"),
        ) == key
    ]
    if key[4] is None:
        status = "unverified_hardware"
    elif peers:
        status = "repeated_runs"
    else:
        status = "single_run"
    return {
        "status": status,
        "comparable_experiment_ids": peers,
        "note": (
            "Repeated runs are kept as separate experiments; identical results are not assumed."
            if peers
            else "No other stored experiment shares this workload, configuration and hardware."
        ),
    }


def _prediction_section(entry: dict) -> dict:
    items = []
    for summary in entry.get("predictions") or []:
        evaluation = store.get_evaluation(summary["prediction_id"]) or {}
        magnitude = evaluation.get("magnitude") or {}
        items.append(
            {
                **summary,
                "scorable": evaluation.get("scorable"),
                "magnitude_ratio_error": magnitude.get("ratio_error"),
                "mechanisms": [
                    {
                        "mechanism_id": m.get("mechanism_id"),
                        "supported": m.get("supported"),
                        "cause_status": m.get("cause_status"),
                    }
                    for m in evaluation.get("mechanisms") or []
                ],
            }
        )
    return {
        "available": bool(items),
        "items": items,
        "note": (
            "Predictions are linked through their Phase 4 evaluation; unevaluated registrations "
            "are not attached to a run."
            if items
            else "No evaluated prediction targets this experiment."
        ),
    }


def record(entry: dict, entries: list[dict]) -> dict:
    return {
        "schema": DETAIL_SCHEMA,
        "identity": {
            "experiment_id": entry["experiment_id"],
            "created_at": entry["created_at"],
            "kind": entry.get("kind"),
            "kernel": entry.get("kernel"),
            "workload": entry.get("workload"),
        },
        "environment": entry.get("environment"),
        "configuration": {
            "executed_strategy": (entry.get("performance") or {}).get("executed_strategy"),
            "config": entry.get("config"),
        },
        "correctness": entry.get("correctness"),
        "performance": entry.get("performance"),
        "comparison": (
            {
                "verdict": (entry.get("explanation") or {}).get("verdict"),
                "class": (entry.get("explanation") or {}).get("comparison_class"),
                "ratio": (entry.get("explanation") or {}).get("ratio"),
                "text": (entry.get("explanation") or {}).get("verdict_text"),
            }
            if (entry.get("explanation") or {}).get("available")
            else {"available": False, "reason": (entry.get("explanation") or {}).get("reason")}
        ),
        "explanation": entry.get("explanation"),
        "prediction": _prediction_section(entry),
        "data_quality": {
            "quality_flags": entry.get("quality_flags"),
            "missing_evidence": entry.get("missing_evidence"),
            "evidence_rows": entry.get("evidence_rows"),
            "labels": entry.get("labels"),
        },
        "reproducibility": _reproducibility(entry, entries),
    }


def detail(experiment_id: int) -> dict:
    entries = build_index()
    entry = next((e for e in entries if e["experiment_id"] == int(experiment_id)), None)
    if entry is None:
        raise LookupError(f"no experiment {experiment_id} in the store")
    return record(entry, entries)
