"""Deterministic insight generation with provenance.

Each insight names the question it answers, the experiments that support it,
the calculation used, its sample size, the exclusions applied, and its
limitation. Observations stay associations: no insight claims a cause.
"""

from __future__ import annotations

import hashlib
from datetime import datetime, timezone

from fable.research.hardware import knowledge

INSIGHTS_SCHEMA = "fable.research.insights/1"


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _id(question: str, ids: list[int]) -> str:
    payload = question + "|" + ",".join(str(i) for i in ids)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def _insight(*, question, method, ids, sample, exclusions, limitation, observed, generated_at) -> dict:
    return {
        "schema": INSIGHTS_SCHEMA,
        "insight_id": _id(question, ids),
        "research_question": question,
        "supporting_experiment_ids": sorted(ids),
        "method": method,
        "sample_count": sample,
        "data_quality_exclusions": exclusions,
        "observed": observed,
        "confidence": limitation,
        "generated_at": generated_at,
    }


def _strategy_insight(report: dict, generated_at: str) -> dict | None:
    if report["status"] != "preliminary":
        return None
    observed = report["observed"]
    block = len(observed["block_faster_ids"])
    single = len(observed["single_faster_ids"])
    ids = observed["block_faster_ids"] + observed["single_faster_ids"] + observed["tie_ids"]
    return _insight(
        question=report["question"],
        method="count of experiments in which each strategy's steady-state median was lower",
        ids=ids,
        sample=len(ids),
        exclusions=report["exclusions"],
        limitation=(
            f"Recorded association on {len(report['hardware_groups'])} hardware group(s); "
            f"n={len(ids)} pairs, so this is a description, not a general rule."
        ),
        observed={
            "block_pipeline_lower_in": block,
            "single_kernel_lower_in": single,
            "tie_in": len(observed["tie_ids"]),
            "n_pairs": observed["n_pairs"],
        },
        generated_at=generated_at,
    )


def _grouped_insight(report: dict, generated_at: str) -> dict | None:
    if report["status"] != "preliminary":
        return None
    observed = report["observed"]
    ids = sorted({i for items in observed.values() for item in items for i in item["experiment_ids"]})
    method = {
        "batch_size_sensitivity": "median baseline/candidate ratio per batch size within one configuration",
        "tile_sensitivity": "median baseline/candidate ratio per block configuration within one workload",
        "hardware_sensitivity": "median baseline/candidate ratio per hardware fingerprint for one configuration",
    }.get(report["pattern_id"], "grouped median ratios")
    return _insight(
        question=report["question"],
        method=method,
        ids=ids,
        sample=len(ids),
        exclusions=report["exclusions"],
        limitation=(
            f"Grouped medians over {report['distinct_configurations']} group(s); "
            "differences are described, not attributed to a cause."
        ),
        observed=observed,
        generated_at=generated_at,
    )


def _failure_insight(report: dict, generated_at: str) -> dict | None:
    if not report["observed"]:
        return None
    ids = sorted(report["supporting_experiment_ids"])
    return _insight(
        question=report["question"],
        method="count of experiments per recorded failure category",
        ids=ids,
        sample=len(ids),
        exclusions=report["exclusions"],
        limitation="Categories overlap and are recorded facts, not severities.",
        observed=report["observed"],
        generated_at=generated_at,
    )


def _prediction_insight(report: dict, generated_at: str) -> dict:
    observed = report["observed"]
    question = report["question"]
    return {
        "schema": INSIGHTS_SCHEMA,
        "insight_id": _id(question, list(observed["scored_prediction_ids"])),
        "research_question": question,
        "supporting_experiment_ids": [],
        "supporting_prediction_ids": observed["scored_prediction_ids"],
        "method": "Phase 4 directional scoring of pre-run predictions only",
        "sample_count": observed["scored"],
        "data_quality_exclusions": report["exclusions"],
        "observed": {
            "registered": observed["registered"],
            "evaluated": observed["evaluated"],
            "scored": observed["scored"],
            "matches": observed["matches"],
            "accuracy": observed["accuracy"],
        },
        "confidence": report["confidence"],
        "generated_at": generated_at,
    }


def _hardware_insight(group: dict, generated_at: str) -> dict | None:
    performance = group["performance"]
    if performance["n"] < 3 or not performance["median_ratio"]:
        return None
    question = f"What has been recorded on hardware {group['hardware_fingerprint']}?"
    return _insight(
        question=question,
        method="distribution of stored baseline/candidate medians for one fingerprint",
        ids=performance["experiment_ids"],
        sample=performance["n"],
        exclusions={
            "baseline_suspect": {
                "n": len(performance["excluded_anomalous"]),
                "experiment_ids": performance["excluded_anomalous"],
            }
        },
        limitation="One hardware group only; no cross-fingerprint generalisation.",
        observed={
            "median_ratio": performance["median_ratio"],
            "min_ratio": performance["min_ratio"],
            "max_ratio": performance["max_ratio"],
            "strategies": group["strategies"],
        },
        generated_at=generated_at,
    )


def generate(entries: list[dict], patterns: dict, hardware: dict | None = None,
             generated_at: str | None = None) -> dict:
    generated = generated_at or _now()
    insights = []
    for report in patterns["patterns"]:
        generator = {
            "strategy_sensitivity": _strategy_insight,
            "batch_size_sensitivity": _grouped_insight,
            "tile_sensitivity": _grouped_insight,
            "hardware_sensitivity": _grouped_insight,
            "failure_recurrence": _failure_insight,
        }.get(report["pattern_id"])
        if generator:
            insight = generator(report, generated)
        elif report["pattern_id"] == "prediction_reliability":
            insight = _prediction_insight(report, generated)
        else:
            insight = None
        if insight:
            insights.append(insight)
    hardware = hardware or knowledge(entries)
    for group in hardware["groups"]:
        if group["hardware_fingerprint"] == "unknown":
            continue  # a hardware claim needs an identified fingerprint
        insight = _hardware_insight(group, generated)
        if insight:
            insights.append(insight)
    return {
        "schema": INSIGHTS_SCHEMA,
        "generated_at": generated,
        "n": len(insights),
        "insights": insights,
    }
