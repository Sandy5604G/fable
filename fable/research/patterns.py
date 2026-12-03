"""Deterministic cross-experiment pattern reports.

Every report states its sample size, distinct configurations, hardware groups,
exclusions, observed relationship and whether the sample is sufficient. Below
the thresholds a pattern is reported as insufficient rather than generalised.
"""

from __future__ import annotations

import statistics

from fable.prediction.metrics import prediction_metrics
from fable.research.failures import catalogue
from fable.research.index import exclusion_summary, has_anomaly

PATTERNS_SCHEMA = "fable.research.patterns/1"
MIN_RUNS = 3
MIN_DISTINCT = 2


def _median(values: list[float]) -> float | None:
    return statistics.median(values) if values else None


def _base(pattern_id: str, question: str, entries: list[dict]) -> dict:
    eligible = [
        e for e in entries
        if e.get("kind") == "optimize"
        and not has_anomaly(e)
        and (e.get("performance") or {}).get("ratio") is not None
    ]
    excluded = exclusion_summary(entries)
    return {
        "schema": PATTERNS_SCHEMA,
        "pattern_id": pattern_id,
        "question": question,
        "n": len(eligible),
        "hardware_groups": sorted(
            {
                (e.get("hardware") or {}).get("hardware_fingerprint") or "unknown"
                for e in eligible
            }
        ),
        "exclusions": excluded,
        "supporting_experiment_ids": [e["experiment_id"] for e in eligible],
        "exceptions": [
            e["experiment_id"]
            for e in entries
            if has_anomaly(e)
            and (e.get("performance") or {}).get("ratio") is not None
        ],
    }


def _finish(report: dict, *, enough: bool, observed: dict, distinct: int) -> dict:
    report["distinct_configurations"] = distinct
    report["observed"] = observed
    report["status"] = "preliminary" if enough else "insufficient_sample"
    report["confidence"] = (
        "preliminary: sample thresholds met on the recorded hardware groups only"
        if enough
        else f"insufficient_sample: {report['n']} run(s) and {distinct} configuration(s); "
             f"at least {MIN_RUNS} runs across {MIN_DISTINCT} configurations are required"
    )
    return report


def _group(entries: list[dict], key) -> dict:
    groups: dict = {}
    for entry in entries:
        groups.setdefault(key(entry), []).append(entry)
    return groups


def _eligible(entries: list[dict]) -> list[dict]:
    return [
        e for e in entries
        if e.get("kind") == "optimize"
        and not has_anomaly(e)
        and (e.get("performance") or {}).get("ratio") is not None
    ]


def batch_size(entries: list[dict]) -> dict:
    report = _base(
        "batch_size_sensitivity",
        "Does a strategy behave differently at small and large batches?",
        entries,
    )
    groups = _group(
        _eligible(entries),
        lambda e: (
            e.get("kernel"), e.get("dtype"),
            (e.get("hardware") or {}).get("hardware_fingerprint"),
            tuple(sorted((e.get("config") or {}).items())),
        ),
    )
    observed = {}
    for key, members in groups.items():
        sizes = {(m.get("dims") or {}).get("M") for m in members}
        if len(members) < MIN_RUNS or len(sizes) < MIN_DISTINCT:
            continue
        per_batch = {}
        for member in members:
            m_value = (member.get("dims") or {}).get("M")
            per_batch.setdefault(m_value, []).append((member["experiment_id"], member["performance"]["ratio"]))
        observed[f"{key[0]}|{key[1]}|{key[2] or 'unknown'}"] = [
            {
                "M": m_value,
                "median_ratio": _median([r for _, r in items]),
                "n": len(items),
                "experiment_ids": [i for i, _ in items],
            }
            for m_value, items in sorted(per_batch.items(), key=lambda kv: (kv[0] is None, kv[0]))
        ]
    return _finish(report, enough=bool(observed), observed=observed, distinct=len(observed))


def tile_sensitivity(entries: list[dict]) -> dict:
    report = _base(
        "tile_sensitivity",
        "Which block configurations correlate with better outcomes?",
        entries,
    )
    with_tiles = [
        e for e in _eligible(entries)
        if isinstance((e.get("config") or {}).get("BLOCK_N"), int)
    ]
    groups = _group(
        with_tiles,
        lambda e: (
            e.get("kernel"), e.get("dtype"),
            (e.get("hardware") or {}).get("hardware_fingerprint"),
            tuple((e.get("dims") or {}).get(axis) for axis in ("M", "K", "H", "N")),
        ),
    )
    observed = {}
    for key, members in groups.items():
        configs = {(m["config"].get("BLOCK_M"), m["config"].get("BLOCK_N")) for m in members}
        if len(members) < MIN_RUNS or len(configs) < MIN_DISTINCT:
            continue
        per_config = {}
        for member in members:
            config_key = f"BLOCK_M={member['config'].get('BLOCK_M')},BLOCK_N={member['config'].get('BLOCK_N')}"
            per_config.setdefault(config_key, []).append((member["experiment_id"], member["performance"]["ratio"]))
        observed[f"{key[0]}|{key[1]}|{key[2] or 'unknown'}|{'/'.join(str(v) for v in key[3])}"] = [
            {
                "config": config_key,
                "median_ratio": _median([r for _, r in items]),
                "n": len(items),
                "experiment_ids": [i for i, _ in items],
            }
            for config_key, items in sorted(per_config.items())
        ]
    return _finish(report, enough=bool(observed), observed=observed, distinct=len(observed))


def strategy_sensitivity(entries: list[dict]) -> dict:
    report = _base(
        "strategy_sensitivity",
        "When does a single kernel lose to a block pipeline?",
        entries,
    )
    members = [
        e for e in entries
        if e.get("kind") == "optimize"
        and not has_anomaly(e)
        and (e.get("performance") or {}).get("single_median_ms") is not None
        and (e.get("performance") or {}).get("block_median_ms") is not None
    ]
    single_faster, block_faster, ties = [], [], []
    for entry in members:
        single = entry["performance"]["single_median_ms"]
        block = entry["performance"]["block_median_ms"]
        (single_faster if single < block else block_faster if block < single else ties).append(
            entry["experiment_id"]
        )
    observed = {
        "single_faster_ids": single_faster,
        "block_faster_ids": block_faster,
        "tie_ids": ties,
        "n_pairs": len(members),
    }
    report["n"] = len(members)
    report["supporting_experiment_ids"] = [e["experiment_id"] for e in members]
    return _finish(report, enough=len(members) >= MIN_RUNS, observed=observed, distinct=len(members))


def hardware_sensitivity(entries: list[dict]) -> dict:
    report = _base(
        "hardware_sensitivity",
        "Does a configuration behave differently across GPU architectures?",
        entries,
    )
    groups = _group(
        _eligible(entries),
        lambda e: (
            e.get("kernel"), e.get("dtype"),
            tuple((e.get("dims") or {}).get(axis) for axis in ("M", "K", "H", "N")),
            tuple(sorted((e.get("config") or {}).items())),
            (e.get("performance") or {}).get("candidate_strategy"),
        ),
    )
    observed = {}
    for key, members in groups.items():
        fingerprints = {(m.get("hardware") or {}).get("hardware_fingerprint") for m in members}
        if len(members) < MIN_RUNS or len(fingerprints) < MIN_DISTINCT:
            continue
        per_fingerprint = {}
        for member in members:
            fingerprint = (member.get("hardware") or {}).get("hardware_fingerprint") or "unknown"
            per_fingerprint.setdefault(fingerprint, []).append(
                (member["experiment_id"], member["performance"]["ratio"])
            )
        observed[f"{key[0]}|{key[1]}|{'/'.join(str(v) for v in key[2])}|{key[4]}"] = [
            {
                "hardware_fingerprint": fingerprint,
                "median_ratio": _median([r for _, r in items]),
                "n": len(items),
                "experiment_ids": [i for i, _ in items],
            }
            for fingerprint, items in sorted(per_fingerprint.items())
        ]
    return _finish(report, enough=bool(observed), observed=observed, distinct=len(observed))


def resource_sensitivity(entries: list[dict]) -> dict:
    report = _base(
        "resource_sensitivity",
        "Do verified resource measurements correlate with performance?",
        entries,
    )
    verified = []
    for entry in entries:
        explanation = entry.get("explanation") or {}
        for cause in explanation.get("causes") or []:
            if cause.get("cause_id") == "resource_pressure" and cause.get("status") == "verified":
                verified.append(entry["experiment_id"])
    report["supporting_experiment_ids"] = sorted(set(verified))
    report["n"] = len(set(verified))
    report["distinct_configurations"] = len(set(verified))
    report["observed"] = {"verified_resource_pressure_ids": sorted(set(verified))}
    if verified:
        report["status"] = "preliminary"
        report["confidence"] = "preliminary: resource evidence was verified on the recorded runs"
    else:
        report["status"] = "unavailable"
        report["confidence"] = (
            "unavailable: resource_pressure cannot be verified while compiled-variant "
            "correspondence is unverified"
        )
    return report


def prediction_reliability() -> dict:
    metrics = prediction_metrics()
    scored = metrics["direction"]["scored"]
    return {
        "schema": PATTERNS_SCHEMA,
        "pattern_id": "prediction_reliability",
        "question": "Which rule-based predictions are most reliable?",
        "n": scored,
        "distinct_configurations": scored,
        "hardware_groups": sorted(set(metrics["breakdowns"]["by_hardware"])),
        "exclusions": {
            "excluded": {
                name: {"n": item["n"], "prediction_ids": item["prediction_ids"]}
                for name, item in metrics["exclusions"].items()
                if item["n"]
            }
        },
        "observed": {
            "registered": metrics["sample"]["registered"],
            "evaluated": metrics["sample"]["evaluated"],
            "scored": scored,
            "matches": metrics["direction"]["matches"],
            "accuracy": metrics["direction"]["accuracy"],
            "scored_prediction_ids": metrics["direction"]["prediction_ids"],
            "calibration": metrics["calibration"],
        },
        "supporting_experiment_ids": [],
        "supporting_prediction_ids": metrics["direction"]["prediction_ids"],
        "exceptions": [],
        "status": "insufficient_sample" if metrics["reliability"]["status"] == "insufficient_sample" else "preliminary",
        "confidence": metrics["reliability"]["note"],
    }


def failure_recurrence(entries: list[dict]) -> dict:
    report = _base(
        "failure_recurrence",
        "Which failure categories repeatedly appear?",
        entries,
    )
    failures = catalogue(entries)
    report.update(
        {
            "n": len(failures["records"]),
            "distinct_configurations": len(failures["by_category"]),
            "observed": failures["by_category"],
            "supporting_experiment_ids": sorted(
                {record["experiment_id"] for record in failures["records"]}
            ),
            "status": "preliminary" if failures["n"] >= 2 else "insufficient_sample",
            "confidence": (
                "counts of recorded failure categories; each is a distinct observation"
                if failures["n"] >= 2
                else "fewer than two failure records; no recurrence is claimed"
            ),
        }
    )
    return report


def discover(entries: list[dict]) -> dict:
    reports = [
        batch_size(entries),
        tile_sensitivity(entries),
        strategy_sensitivity(entries),
        hardware_sensitivity(entries),
        resource_sensitivity(entries),
        failure_recurrence(entries),
    ]
    reports.append(prediction_reliability())
    return {
        "schema": PATTERNS_SCHEMA,
        "n_patterns": len(reports),
        "patterns": reports,
    }
