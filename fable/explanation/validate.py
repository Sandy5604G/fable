"""Strict validation for ``fable.explanation/1`` records.

The validator refuses records it cannot trust; it never repairs them. The rules
enforced here are the ones hashed into ``rules_hash`` (see ``schema.RULES``).
"""

from __future__ import annotations

import uuid
from datetime import datetime

from fable.explanation.schema import (
    AGREEMENTS,
    ATTRIBUTIONS,
    BASELINE_STABILITY,
    CAUSE_IDS,
    CAUSE_STATUSES,
    COUNTER_TEST_STATUSES,
    DIRECTIONS,
    FACT_LABELS,
    GENERATION_MODES,
    MODEL_VERSION,
    PATHS,
    SCHEMA_ID,
    UNKNOWN_HANDLING,
    VERDICT_CLASSES,
    VERIFIED_REQUIREMENTS,
    is_finite_number,
    prediction_hash,
    rules_hash,
)


class ExplanationError(ValueError):
    """Raised when a record violates the contract."""

    def __init__(self, field: str, message: str):
        super().__init__(f"{field}: {message}")
        self.field = field
        self.message = message


TOP_LEVEL = {
    "schema", "explanation_id", "run_uid", "experiment_id", "kernel", "model_version",
    "rules_hash", "generated_at", "run_started_at", "generation_mode", "facts",
    "strategy_rows", "comparisons", "verdict", "causes", "omitted_causes",
    "predictions", "data_quality", "evidence_completeness",
}
FACT_FIELDS = {
    "key", "value", "label", "unit", "source", "method", "evidence_ref", "same_run",
    "inputs", "model", "reason",
}
CAUSE_FIELDS = {
    "cause_id", "title", "claim", "status", "subject_path", "evidence", "calculation",
    "source", "limitations", "attribution", "contribution", "hypothesis",
    "missing_evidence", "counter_test",
}
COUNTER_TEST_FIELDS = {"kind", "description", "status", "evidence_ref"}
PREDICTION_FIELDS = {
    "prediction_id", "model_version", "target", "predicted_direction",
    "predicted_mechanisms", "predicted_steady_ms", "confidence", "confidence_basis",
    "registered_at", "registered_by", "hash",
}
EVALUATION_FIELDS = {
    "evaluation_id", "prediction_id", "experiment_id", "direction_agreement",
    "mechanism_agreement", "cause_agreement", "unknown_handling", "post_hoc",
    "ratio_error", "evaluated_at", "evaluator_version",
}
STRATEGY_ROW_FIELDS = {
    "path", "available", "first_call_ms", "compile_cache_hit", "steady",
    "correctness", "unavailability_reason",
}
COMPARISON_FIELDS = {
    "baseline_path", "candidate_path", "baseline_median_ms", "candidate_median_ms",
    "ratio", "ratio_p10_p90", "ratio_source", "dispersion", "class", "correctness",
}
VERDICT_FIELDS = {"class", "text", "references", "primary_candidate", "parity_rule"}
DATA_QUALITY_FIELDS = {"baseline_stability", "flags", "historical_record"}


def _keys(obj: dict, allowed: set, where: str) -> None:
    unknown = sorted(set(obj) - allowed)
    if unknown:
        raise ExplanationError(where, f"unknown field(s): {unknown}")


def _enum(value, allowed, where: str) -> None:
    if value not in allowed:
        raise ExplanationError(where, f"must be one of {list(allowed)}, got {value!r}")


def _iso(value, where: str) -> datetime:
    if not isinstance(value, str):
        raise ExplanationError(where, "must be an ISO-8601 string")
    try:
        return datetime.fromisoformat(value)
    except ValueError as exc:
        raise ExplanationError(where, f"not ISO-8601: {value!r}") from exc


def _uuid(value, where: str) -> None:
    try:
        uuid.UUID(str(value))
    except (ValueError, AttributeError, TypeError) as exc:
        raise ExplanationError(where, "must be a UUID") from exc


def _finite_or_null(value, where: str) -> None:
    if value is None:
        return
    if not is_finite_number(value):
        raise ExplanationError(where, f"must be a finite number or null, got {value!r}")


def _facts(record: dict) -> dict:
    facts = record.get("facts")
    if not isinstance(facts, list) or not facts:
        raise ExplanationError("facts", "must be a non-empty list")
    index: dict = {}
    for i, fact in enumerate(facts):
        where = f"facts[{i}]"
        if not isinstance(fact, dict):
            raise ExplanationError(where, "must be an object")
        _keys(fact, FACT_FIELDS, where)
        key = fact.get("key")
        if not isinstance(key, str) or not key:
            raise ExplanationError(f"{where}.key", "must be a non-empty string")
        if key in index:
            raise ExplanationError(f"{where}.key", f"duplicate fact key {key!r}")
        _enum(fact.get("label"), FACT_LABELS, f"{where}.label")

        value = fact.get("value")
        label = fact["label"]
        if value is None:
            if label != "unavailable":
                raise ExplanationError(where, "null value requires label 'unavailable'")
            if not fact.get("reason"):
                raise ExplanationError(where, "unavailable fact needs a reason")
        else:
            if label == "unavailable":
                raise ExplanationError(where, "label 'unavailable' requires value null")
            if isinstance(value, float) and not is_finite_number(value):
                raise ExplanationError(where, "NaN/Infinity is not allowed")

        if label == "derived" and not fact.get("inputs"):
            raise ExplanationError(where, "derived fact must list its inputs")
        if label == "estimated" and not fact.get("model"):
            raise ExplanationError(where, "estimated fact must name its model")
        if fact.get("same_run") is not True and label in ("measured", "derived", "estimated"):
            raise ExplanationError(where, "same_run must be true for non-unavailable facts")
        index[key] = fact
    return index


def _strategy_rows(record: dict, kernel: str) -> None:
    rows = record.get("strategy_rows")
    if not isinstance(rows, list) or not rows:
        raise ExplanationError("strategy_rows", "must be a non-empty list")
    seen = set()
    for i, row in enumerate(rows):
        where = f"strategy_rows[{i}]"
        _keys(row, STRATEGY_ROW_FIELDS, where)
        path = row.get("path")
        _enum(path, PATHS, f"{where}.path")
        if path in seen:
            raise ExplanationError(f"{where}.path", f"duplicate path {path!r}")
        seen.add(path)
        if path == "block_pipeline" and kernel != "fused_mlp":
            raise ExplanationError(
                where, "block_pipeline is only defined for the fused_mlp kernel"
            )
        if not isinstance(row.get("available"), bool):
            raise ExplanationError(f"{where}.available", "must be a bool")
        steady = row.get("steady")
        if not isinstance(steady, dict):
            raise ExplanationError(f"{where}.steady", "must be an object")
        _keys(steady, {"median_ms", "p10_ms", "p90_ms", "n"}, f"{where}.steady")
        _finite_or_null(steady.get("median_ms"), f"{where}.steady.median_ms")
        if row["available"] and steady.get("median_ms") is None:
            raise ExplanationError(where, "an available path needs a steady-state median")
        if not row["available"] and not row.get("unavailability_reason"):
            raise ExplanationError(where, "an unavailable path needs a reason")
        _finite_or_null(row.get("first_call_ms"), f"{where}.first_call_ms")


def _comparisons(record: dict, rows: dict) -> None:
    comparisons = record.get("comparisons")
    if not isinstance(comparisons, list):
        raise ExplanationError("comparisons", "must be a list")
    for i, comp in enumerate(comparisons):
        where = f"comparisons[{i}]"
        _keys(comp, COMPARISON_FIELDS, where)
        base, cand = comp.get("baseline_path"), comp.get("candidate_path")
        _enum(base, PATHS, f"{where}.baseline_path")
        _enum(cand, PATHS, f"{where}.candidate_path")
        if base == cand:
            raise ExplanationError(where, "baseline and candidate must differ")
        if comp.get("ratio_source") != "steady_only":
            raise ExplanationError(
                f"{where}.ratio_source", "speedup may only be computed from steady-state latency"
            )
        base_med = comp.get("baseline_median_ms")
        cand_med = comp.get("candidate_median_ms")
        _finite_or_null(base_med, f"{where}.baseline_median_ms")
        _finite_or_null(cand_med, f"{where}.candidate_median_ms")
        ratio = comp.get("ratio")
        _finite_or_null(ratio, f"{where}.ratio")
        if base_med is not None and cand_med is not None:
            if not cand_med > 0:
                raise ExplanationError(where, "candidate latency must be positive")
            expected = base_med / cand_med
            if ratio is None or abs(ratio - expected) > 1e-6 * max(1.0, abs(expected)):
                raise ExplanationError(
                    f"{where}.ratio", f"does not equal baseline/candidate ({expected:.6f})"
                )
        elif ratio is not None:
            raise ExplanationError(where, "ratio requires both steady-state medians")
        _enum(comp.get("class"), VERDICT_CLASSES, f"{where}.class")
        spread = comp.get("ratio_p10_p90")
        if spread is not None and (
            not isinstance(spread, list) or len(spread) != 2
        ):
            raise ExplanationError(f"{where}.ratio_p10_p90", "must be [low, high] or null")


def _causes(record: dict, facts: dict) -> dict:
    causes = record.get("causes")
    if not isinstance(causes, list) or not causes:
        raise ExplanationError("causes", "must be a non-empty list")
    index = {}
    for i, cause in enumerate(causes):
        where = f"causes[{i}]"
        if not isinstance(cause, dict):
            raise ExplanationError(where, "must be an object")
        _keys(cause, CAUSE_FIELDS, where)
        cid = cause.get("cause_id")
        _enum(cid, CAUSE_IDS, f"{where}.cause_id")
        _enum(cause.get("status"), CAUSE_STATUSES, f"{where}.status")
        _enum(cause.get("subject_path"), PATHS, f"{where}.subject_path")
        slot = (cid, cause["subject_path"])
        if slot in index:
            raise ExplanationError(where, f"duplicate cause {cid} for {slot[1]}")
        index[slot] = cause
        if cause.get("contribution") is not None:
            raise ExplanationError(
                f"{where}.contribution",
                "v1 forbids individual percentage contributions; use attribution instead",
            )
        attribution = cause.get("attribution")
        if attribution is not None:
            _enum(attribution, ATTRIBUTIONS, f"{where}.attribution")

        evidence = cause.get("evidence")
        if not isinstance(evidence, list):
            raise ExplanationError(f"{where}.evidence", "must be a list of fact keys")
        for key in evidence:
            if key not in facts:
                raise ExplanationError(f"{where}.evidence", f"unknown fact {key!r}")

        status = cause["status"]
        if status == "verified":
            for key in evidence:
                fact = facts[key]
                if fact["label"] not in ("measured", "derived"):
                    raise ExplanationError(
                        f"{where}.evidence",
                        f"verified cause cites {key!r} whose label is {fact['label']!r}",
                    )
                if fact.get("same_run") is not True:
                    raise ExplanationError(
                        f"{where}.evidence", f"verified cause cites {key!r} from another run"
                    )
            required = VERIFIED_REQUIREMENTS[cid]
            absent = [k for k in required if k not in evidence]
            if absent:
                raise ExplanationError(
                    f"{where}.evidence", f"verified cause is missing required facts {absent}"
                )
            if attribution is None:
                raise ExplanationError(where, "a verified cause needs an attribution")
        elif status == "inferred":
            if not any(facts[k]["label"] == "estimated" for k in evidence):
                raise ExplanationError(
                    f"{where}.evidence", "an inferred cause must cite an estimated fact"
                )
            if attribution is None:
                raise ExplanationError(where, "an inferred cause needs an attribution")
        elif status == "suspected":
            if not cause.get("hypothesis"):
                raise ExplanationError(where, "a suspected cause needs a hypothesis")
            if not cause.get("missing_evidence"):
                raise ExplanationError(where, "a suspected cause needs missing_evidence")
            if not cause.get("counter_test"):
                raise ExplanationError(where, "a suspected cause needs a counter_test")
        else:  # unknown
            if not cause.get("missing_evidence"):
                raise ExplanationError(where, "an unknown cause must name the missing evidence")

        counter = cause.get("counter_test")
        if counter is not None:
            _keys(counter, COUNTER_TEST_FIELDS, f"{where}.counter_test")
            _enum(
                counter.get("status"),
                COUNTER_TEST_STATUSES,
                f"{where}.counter_test.status",
            )
            if not counter.get("description"):
                raise ExplanationError(f"{where}.counter_test.description", "must not be empty")
    return index


def _omitted(record: dict, cause_index: dict) -> None:
    omitted = record.get("omitted_causes")
    if not isinstance(omitted, list):
        raise ExplanationError("omitted_causes", "must be a list")
    seen = set()
    for i, item in enumerate(omitted):
        where = f"omitted_causes[{i}]"
        _keys(item, {"cause_id", "subject_path", "reason"}, where)
        _enum(item.get("cause_id"), CAUSE_IDS, f"{where}.cause_id")
        _enum(item.get("subject_path"), PATHS, f"{where}.subject_path")
        if item.get("reason") != "not_applicable":
            raise ExplanationError(
                f"{where}.reason", "omission is only allowed for not_applicable"
            )
        slot = (item["cause_id"], item["subject_path"])
        if slot in seen:
            raise ExplanationError(where, "duplicate omission")
        if slot in cause_index:
            raise ExplanationError(where, "cause is both evaluated and omitted")
        seen.add(slot)


def _predictions(record: dict) -> dict:
    predictions = record.get("predictions")
    if not isinstance(predictions, list):
        raise ExplanationError("predictions", "must be a list")
    index = {}
    run_started = _iso(record.get("run_started_at"), "run_started_at")
    for i, item in enumerate(predictions):
        where = f"predictions[{i}]"
        _keys(item, {"prediction", "evaluation"}, where)
        pred = item.get("prediction")
        if not isinstance(pred, dict):
            raise ExplanationError(f"{where}.prediction", "must be an object")
        _keys(pred, PREDICTION_FIELDS, f"{where}.prediction")
        _uuid(pred.get("prediction_id"), f"{where}.prediction.prediction_id")
        target = pred.get("target") or {}
        if not isinstance(target, dict):
            raise ExplanationError(f"{where}.prediction.target", "must be an object")
        for axis in ("M", "K", "H", "N"):
            if not isinstance(target.get(axis), int):
                raise ExplanationError(
                    f"{where}.prediction.target.{axis}", "must be an integer"
                )
        if target.get("strategy") not in ("fused_single", "block_pipeline"):
            raise ExplanationError(
                f"{where}.prediction.target.strategy", "must name a candidate path"
            )
        _enum(pred.get("predicted_direction"), DIRECTIONS, f"{where}.prediction.predicted_direction")
        registered = _iso(pred.get("registered_at"), f"{where}.prediction.registered_at")
        expected_hash = prediction_hash(pred)
        if pred.get("hash") != expected_hash:
            raise ExplanationError(f"{where}.prediction.hash", "does not match the payload")
        index[pred["prediction_id"]] = pred

        evaluation = item.get("evaluation")
        if evaluation is None:
            continue
        _keys(evaluation, EVALUATION_FIELDS, f"{where}.evaluation")
        if evaluation.get("prediction_id") != pred["prediction_id"]:
            raise ExplanationError(f"{where}.evaluation.prediction_id", "does not match")
        _enum(
            evaluation.get("direction_agreement"),
            AGREEMENTS,
            f"{where}.evaluation.direction_agreement",
        )
        _enum(
            evaluation.get("unknown_handling"),
            UNKNOWN_HANDLING,
            f"{where}.evaluation.unknown_handling",
        )
        _enum(
            evaluation.get("cause_agreement"),
            ("supported", "contradicted", "not_evaluable"),
            f"{where}.evaluation.cause_agreement",
        )
        post_hoc = registered >= run_started
        if bool(evaluation.get("post_hoc")) != post_hoc:
            raise ExplanationError(
                f"{where}.evaluation.post_hoc",
                "must equal (registered_at >= run_started_at)",
            )
    return index


def _verdict(record: dict, cause_index: dict) -> None:
    verdict = record.get("verdict")
    if not isinstance(verdict, dict):
        raise ExplanationError("verdict", "must be an object")
    _keys(verdict, VERDICT_FIELDS, "verdict")
    _enum(verdict.get("class"), VERDICT_CLASSES, "verdict.class")
    text = verdict.get("text")
    if not isinstance(text, str) or not text.strip():
        raise ExplanationError("verdict.text", "must be a non-empty string")
    references = verdict.get("references")
    if not isinstance(references, list):
        raise ExplanationError("verdict.references", "must be a list of cause ids")
    for cid in references:
        hit = [c for (c_id, _), c in cause_index.items() if c_id == cid]
        if not hit:
            raise ExplanationError("verdict.references", f"unknown cause {cid!r}")
        if all(c["status"] not in ("verified", "inferred") for c in hit):
            raise ExplanationError(
                "verdict.references",
                f"a verdict may only name verified or inferred causes; {cid!r} is not",
            )


def _data_quality(record: dict) -> None:
    quality = record.get("data_quality")
    if not isinstance(quality, dict):
        raise ExplanationError("data_quality", "must be an object")
    _keys(quality, DATA_QUALITY_FIELDS, "data_quality")
    _enum(quality.get("baseline_stability"), BASELINE_STABILITY, "data_quality.baseline_stability")
    if not isinstance(quality.get("flags"), list):
        raise ExplanationError("data_quality.flags", "must be a list")
    if not isinstance(quality.get("historical_record"), bool):
        raise ExplanationError("data_quality.historical_record", "must be a bool")


def validate_record(record: dict) -> None:
    """Raise ``ExplanationError`` if the record violates ``fable.explanation/1``."""
    if not isinstance(record, dict):
        raise ExplanationError("record", "must be an object")
    _keys(record, TOP_LEVEL, "record")

    if record.get("schema") != SCHEMA_ID:
        raise ExplanationError("schema", f"must be {SCHEMA_ID!r}")
    if record.get("model_version") != MODEL_VERSION:
        raise ExplanationError("model_version", f"must be {MODEL_VERSION!r}")
    if record.get("rules_hash") != rules_hash():
        raise ExplanationError("rules_hash", "does not match the current rule table")
    _uuid(record.get("explanation_id"), "explanation_id")
    _uuid(record.get("run_uid"), "run_uid")
    _iso(record.get("generated_at"), "generated_at")
    _iso(record.get("run_started_at"), "run_started_at")
    _enum(record.get("generation_mode"), GENERATION_MODES, "generation_mode")
    if not isinstance(record.get("kernel"), str) or not record["kernel"]:
        raise ExplanationError("kernel", "must be a non-empty string")
    exp_id = record.get("experiment_id")
    if exp_id is not None and not isinstance(exp_id, int):
        raise ExplanationError("experiment_id", "must be an integer or null")

    facts = _facts(record)
    _strategy_rows(record, record["kernel"])
    _comparisons(record, {})
    causes = _causes(record, facts)
    _omitted(record, causes)
    _verdict(record, causes)
    _predictions(record)
    _data_quality(record)

    counts = {"verified": 0, "inferred": 0, "suspected": 0, "unknown": 0}
    for cause in record["causes"]:
        counts[cause["status"]] += 1
    if record.get("evidence_completeness") != counts:
        raise ExplanationError("evidence_completeness", "does not match the causes")
