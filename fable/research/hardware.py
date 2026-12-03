"""Hardware-specific knowledge, kept attached to the fingerprint that produced it.

Each group is built only from experiments recorded on that hardware. Nothing is
generalised across fingerprints, and the unknown group is kept separate because
an unrecorded machine cannot be treated as any known one.
"""

from __future__ import annotations

import statistics

from fable.research.index import has_anomaly

HARDWARE_SCHEMA = "fable.research.hardware/1"


def _configuration_key(config: dict) -> tuple:
    return tuple(sorted((config or {}).items()))


def _group_report(fingerprint: str, members: list[dict]) -> dict:
    environments = [m.get("environment") or {} for m in members]
    eligible = [
        m for m in members
        if not has_anomaly(m) and (m.get("performance") or {}).get("ratio") is not None
    ]
    ratios = [m["performance"]["ratio"] for m in eligible]
    correctness_counts: dict[str, int] = {}
    cause_statuses: dict[str, dict[str, int]] = {}
    predictions = {"evaluated": 0, "scored": 0, "matches": 0}
    for member in members:
        status = (member.get("correctness") or {}).get("status")
        correctness_counts[status] = correctness_counts.get(status, 0) + 1
        for cause in (member.get("explanation") or {}).get("causes") or []:
            statuses = cause_statuses.setdefault(cause["cause_id"], {})
            statuses[cause["status"]] = statuses.get(cause["status"], 0) + 1
        for prediction in member.get("predictions") or []:
            predictions["evaluated"] += 1
            if prediction.get("agreement") in ("match", "mismatch"):
                predictions["scored"] += 1
            if prediction.get("agreement") == "match":
                predictions["matches"] += 1
    configs: dict[tuple, list[int]] = {}
    for member in members:
        configs.setdefault(_configuration_key(member.get("config")), []).append(member["experiment_id"])
    return {
        "hardware_fingerprint": fingerprint,
        "experiments": len(members),
        "experiment_ids": [m["experiment_id"] for m in members],
        "gpu_names": sorted({env.get("gpu_name") for env in environments if env.get("gpu_name")}),
        "compute_capabilities": sorted(
            {env.get("compute_capability") for env in environments if env.get("compute_capability")}
        ),
        "driver_versions": sorted({env.get("driver_version") for env in environments if env.get("driver_version")}),
        "cuda_available": sorted({env.get("cuda_available") for env in environments if env.get("cuda_available") is not None}),
        "workloads": sorted(
            {
                f"{m.get('kernel')}|{'/'.join(str((m.get('dims') or {}).get(axis)) for axis in ('M', 'K', 'H', 'N'))}|{m.get('dtype')}"
                for m in members
            }
        ),
        "strategies": sorted(
            {(m.get("performance") or {}).get("candidate_strategy") for m in members} - {None}
        ),
        "configurations": [
            {"config": dict(config), "n": len(ids), "experiment_ids": ids}
            for config, ids in sorted(configs.items())
        ],
        "performance": {
            "n": len(ratios),
            "median_ratio": statistics.median(ratios) if ratios else None,
            "min_ratio": min(ratios) if ratios else None,
            "max_ratio": max(ratios) if ratios else None,
            "experiment_ids": [m["experiment_id"] for m in eligible],
            "excluded_anomalous": [m["experiment_id"] for m in members if has_anomaly(m)],
        },
        "correctness": correctness_counts,
        "explanation_statuses": cause_statuses,
        "predictions": predictions,
    }


def knowledge(entries: list[dict]) -> dict:
    groups: dict[str, list[dict]] = {}
    for entry in entries:
        fingerprint = (entry.get("hardware") or {}).get("hardware_fingerprint") or "unknown"
        groups.setdefault(fingerprint, []).append(entry)
    reports = [_group_report(fingerprint, members) for fingerprint, members in sorted(groups.items())]
    return {
        "schema": HARDWARE_SCHEMA,
        "n_groups": len(reports),
        "groups": reports,
        "note": (
            "Insights stay associated with the fingerprint that recorded them. Two NVIDIA GPUs "
            "with different fingerprints are not treated as interchangeable, and the unknown "
            "group is never merged into a known one."
        ),
    }
