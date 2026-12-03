"""The five record objects of ``fable.explanation/1``.

These are plain dataclasses with explicit ``as_dict`` methods. Validation is a
separate gate over dictionaries (``fable.explanation.validate``) so imported
JSON passes through exactly the same checks as in-process construction.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from fable.explanation.schema import (
    MODEL_VERSION,
    SCHEMA_ID,
    prediction_hash,
)


@dataclass
class Fact:
    key: str
    value: Any
    label: str
    unit: str | None = None
    source: str | None = None
    method: str | None = None
    evidence_ref: str | None = None
    same_run: bool = True
    inputs: list[str] | None = None
    model: str | None = None
    reason: str | None = None

    def as_dict(self) -> dict:
        payload = {
            "key": self.key,
            "value": self.value,
            "label": self.label,
            "unit": self.unit,
            "source": self.source,
            "method": self.method,
            "evidence_ref": self.evidence_ref,
            "same_run": self.same_run,
        }
        if self.inputs is not None:
            payload["inputs"] = list(self.inputs)
        if self.model is not None:
            payload["model"] = self.model
        if self.reason is not None:
            payload["reason"] = self.reason
        return payload


@dataclass
class Cause:
    cause_id: str
    title: str
    claim: str
    status: str
    subject_path: str
    evidence: list[str] = field(default_factory=list)
    calculation: str | None = None
    source: str | None = None
    limitations: list[str] = field(default_factory=list)
    attribution: str | None = None
    contribution: float | None = None
    hypothesis: str | None = None
    missing_evidence: list[str] = field(default_factory=list)
    counter_test: dict | None = None

    def as_dict(self) -> dict:
        return {
            "cause_id": self.cause_id,
            "title": self.title,
            "claim": self.claim,
            "status": self.status,
            "subject_path": self.subject_path,
            "evidence": list(self.evidence),
            "calculation": self.calculation,
            "source": self.source,
            "limitations": list(self.limitations),
            "attribution": self.attribution,
            "contribution": self.contribution,
            "hypothesis": self.hypothesis,
            "missing_evidence": list(self.missing_evidence),
            "counter_test": dict(self.counter_test) if self.counter_test else None,
        }


@dataclass
class Prediction:
    prediction_id: str
    target: dict
    predicted_direction: str
    predicted_mechanisms: dict
    confidence: str
    confidence_basis: str
    registered_at: str
    registered_by: str
    predicted_steady_ms: float | None = None
    model_version: str = MODEL_VERSION
    hash: str | None = None

    def as_dict(self) -> dict:
        payload = {
            "prediction_id": self.prediction_id,
            "model_version": self.model_version,
            "target": dict(self.target),
            "predicted_direction": self.predicted_direction,
            "predicted_mechanisms": dict(self.predicted_mechanisms),
            "predicted_steady_ms": self.predicted_steady_ms,
            "confidence": self.confidence,
            "confidence_basis": self.confidence_basis,
            "registered_at": self.registered_at,
            "registered_by": self.registered_by,
        }
        payload["hash"] = self.hash or prediction_hash(payload)
        return payload


@dataclass
class Evaluation:
    evaluation_id: str
    prediction_id: str
    experiment_id: int | None
    direction_agreement: str
    mechanism_agreement: list[dict] = field(default_factory=list)
    cause_agreement: str = "not_evaluable"
    unknown_handling: str = "not_applicable"
    post_hoc: bool = False
    evaluated_at: str = ""
    evaluator_version: str = MODEL_VERSION
    ratio_error: float | None = None

    def as_dict(self) -> dict:
        return {
            "evaluation_id": self.evaluation_id,
            "prediction_id": self.prediction_id,
            "experiment_id": self.experiment_id,
            "direction_agreement": self.direction_agreement,
            "mechanism_agreement": [dict(m) for m in self.mechanism_agreement],
            "cause_agreement": self.cause_agreement,
            "unknown_handling": self.unknown_handling,
            "post_hoc": bool(self.post_hoc),
            "ratio_error": self.ratio_error,
            "evaluated_at": self.evaluated_at,
            "evaluator_version": self.evaluator_version,
        }


@dataclass
class ExplanationRecord:
    explanation_id: str
    run_uid: str
    experiment_id: int | None
    kernel: str
    run_started_at: str
    generated_at: str
    generation_mode: str
    facts: list[Fact]
    strategy_rows: list[dict]
    comparisons: list[dict]
    verdict: dict
    causes: list[Cause]
    omitted_causes: list[dict] = field(default_factory=list)
    predictions: list[dict] = field(default_factory=list)
    data_quality: dict = field(default_factory=dict)
    model_version: str = MODEL_VERSION
    rules_hash: str = ""

    def evidence_completeness(self) -> dict:
        counts = {"verified": 0, "inferred": 0, "suspected": 0, "unknown": 0}
        for cause in self.causes:
            counts[cause.status] = counts.get(cause.status, 0) + 1
        return counts

    def as_dict(self) -> dict:
        from fable.explanation.schema import rules_hash as compute_rules_hash

        return {
            "schema": SCHEMA_ID,
            "explanation_id": self.explanation_id,
            "run_uid": self.run_uid,
            "experiment_id": self.experiment_id,
            "kernel": self.kernel,
            "model_version": self.model_version,
            "rules_hash": self.rules_hash or compute_rules_hash(),
            "generated_at": self.generated_at,
            "run_started_at": self.run_started_at,
            "generation_mode": self.generation_mode,
            "facts": [f.as_dict() for f in self.facts],
            "strategy_rows": [dict(r) for r in self.strategy_rows],
            "comparisons": [dict(c) for c in self.comparisons],
            "verdict": dict(self.verdict),
            "causes": [c.as_dict() for c in self.causes],
            "omitted_causes": [dict(o) for o in self.omitted_causes],
            "predictions": [dict(p) for p in self.predictions],
            "data_quality": dict(self.data_quality),
            "evidence_completeness": self.evidence_completeness(),
        }
