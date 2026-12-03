"""Assemble a validated ``fable.explanation/1`` record from stored evidence.

A record describes exactly one stored run. Comparisons never cross
experiments, workload shapes or machines, and no aggregate is produced.

Pipeline (fixed order, no LLM, no re-measurement):

    load_experiment  -> evidence_loader
    build_facts      -> facts
    build_strategy_rows / build_comparisons -> comparison
    analyzers.run    -> eight analyzers + classifier
    build_verdict    -> verdict
    ExplanationRecord.as_dict -> validate_record

Identities are derived from the stored record, so explaining the same
experiment twice produces the same record apart from ``generated_at``.
"""

from __future__ import annotations

import uuid
from datetime import datetime, timezone

from fable.explanation import analyzers
from fable.explanation.comparison import build_comparisons, build_strategy_rows
from fable.explanation.evidence_loader import (
    baseline_anomalous,
    correctness_ok,
    load_experiment,
)
from fable.explanation.facts import build_facts
from fable.explanation.models import ExplanationRecord
from fable.explanation.schema import MIN_SAMPLES_FOR_INTERVAL, rules_hash
from fable.explanation.validate import validate_record
from fable.explanation.verdict import build_verdict

NAMESPACE = uuid.NAMESPACE_URL


def _identity(loaded) -> tuple[str, str]:
    name = f"{loaded.experiment_id}|{loaded.created_at}"
    run_uid = str(uuid.uuid5(NAMESPACE, f"fable.run/{name}"))
    explanation_id = str(uuid.uuid5(NAMESPACE, f"fable.explanation/{name}|{rules_hash()}"))
    return explanation_id, run_uid


def _data_quality(loaded, facts: dict) -> dict:
    anomalous = baseline_anomalous(loaded)
    if anomalous:
        stability = "anomalous"
    else:
        route = loaded.paths.get("pytorch_eager")
        enough = (
            loaded.generation_mode == "live"
            and route is not None
            and (route.steady.get("n") or 0) >= MIN_SAMPLES_FOR_INTERVAL
            and route.steady.get("p10_ms") is not None
            and route.steady.get("p90_ms") is not None
        )
        stability = "ok" if enough else "unknown"

    flags = [str(flag.get("code")) for flag in loaded.quality_flags if flag.get("code")]
    if loaded.generation_mode == "historical":
        flags.append("historical_record")
    if facts["sm_count"].label == "unavailable":
        flags.append("sm_count_not_recorded")
    if facts["kernel_source_hash"].label == "unavailable":
        flags.append("kernel_source_not_hashed")
    if facts["config_correspondence"].label == "unavailable":
        flags.append(
            "config_correspondence_unverified"
            if facts["n_regs"].label != "unavailable"
            else "compiler_metadata_not_persisted"
        )
    if facts["baseline_p10_ms"].label == "unavailable":
        flags.append("samples_not_persisted")
    if facts["allclose"].label == "unavailable":
        flags.append("correctness_not_recorded")
    if facts["achieved_occupancy_pct"].label == "unavailable":
        flags.append("profiler_counters_not_recorded")
    deduped = list(dict.fromkeys(flags))
    return {
        "baseline_stability": stability,
        "flags": deduped,
        "historical_record": loaded.generation_mode == "historical",
    }


def explain_experiment(experiment_id: int) -> dict:
    """Return a record that passes ``validate_record`` without post-processing."""
    loaded = load_experiment(experiment_id)
    facts, index = build_facts(loaded)
    ok = correctness_ok(loaded)
    anomalous = baseline_anomalous(loaded)

    rows = build_strategy_rows(loaded)
    comparisons, _dispersion = build_comparisons(loaded)
    causes, omitted = analyzers.run(loaded, index, correctness_ok=ok)
    verdict = build_verdict(
        loaded,
        comparisons,
        causes,
        baseline_anomalous=anomalous,
        correctness_ok=ok,
    )

    explanation_id, run_uid = _identity(loaded)
    record = ExplanationRecord(
        explanation_id=explanation_id,
        run_uid=run_uid,
        experiment_id=loaded.experiment_id,
        kernel=loaded.kernel,
        run_started_at=loaded.created_at,
        generated_at=datetime.now(timezone.utc).isoformat(),
        generation_mode=loaded.generation_mode,
        facts=facts,
        strategy_rows=rows,
        comparisons=comparisons,
        verdict=verdict,
        causes=causes,
        omitted_causes=omitted,
        predictions=[],
        data_quality=_data_quality(loaded, index),
        rules_hash=rules_hash(),
    )
    payload = record.as_dict()
    validate_record(payload)
    return payload
