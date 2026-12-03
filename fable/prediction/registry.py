"""Register a performance prediction before its target experiment runs.

Pre-run inputs (everything this module is allowed to see):

    workload dims M, K, H, N; dtype; kernel
    candidate strategy and its launch configuration
    target hardware fingerprint and installation identity
    the prediction, its confidence and its stated basis

Post-run observations (never accepted here):

    measured latencies and samples, correctness results, explanation records,
    verdicts and cause statuses

The separation is structural, not advisory: :func:`register_prediction` has no
parameter for a measurement or an explanation, and a registration aimed at an
experiment that already exists is refused unless it is explicitly labelled a
historical fixture.
"""

from __future__ import annotations

import uuid
from datetime import datetime, timezone

from fable import store
from fable.core import identity
from fable.explanation.models import Prediction
from fable.explanation.schema import canonical_json, is_finite_number
from fable.prediction.errors import PredictionError
from fable.prediction.schema import (
    CANDIDATE_STRATEGIES,
    CONFIDENCES,
    METHODS,
    PREDICTED_DIRECTIONS,
    PREDICTION_SCHEMA,
    prediction_rules_hash,
)
from fable.prediction.temporal import _parse

AXES = ("M", "K", "H", "N")


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _target_key(target: dict) -> str:
    return canonical_json(target)


def _validated_target(target) -> dict:
    if not isinstance(target, dict):
        raise PredictionError("target", "must be an object")
    cleaned = dict(target)
    for axis in AXES:
        value = cleaned.get(axis)
        if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
            raise PredictionError(f"target.{axis}", "must be a recorded positive integer")
    if cleaned.get("strategy") not in CANDIDATE_STRATEGIES:
        raise PredictionError(
            "target.strategy", f"must be one of {list(CANDIDATE_STRATEGIES)}"
        )
    if "dtype" in cleaned and not isinstance(cleaned["dtype"], str):
        raise PredictionError("target.dtype", "must be a string when present")
    if "config" in cleaned and not isinstance(cleaned["config"], dict):
        raise PredictionError("target.config", "must be an object when present")
    fingerprint = cleaned.get("hardware_fingerprint")
    if fingerprint is not None and not isinstance(fingerprint, str):
        raise PredictionError("target.hardware_fingerprint", "must be a string or null")
    return cleaned


def _refuse_named_experiment(target: dict, historical: bool) -> None:
    if historical:
        return
    if "experiment_id" in target:
        raise PredictionError(
            "target.experiment_id",
            "a pre-run target is described by workload and strategy, not by an experiment id",
        )


def register_prediction(
    *,
    target: dict,
    predicted_direction: str,
    predicted_mechanisms: dict,
    confidence: str,
    confidence_basis: str,
    registered_by: str,
    method: str,
    predicted_steady_ms: float | None = None,
    registered_at: str | None = None,
    historical: bool = False,
    limitations: list[str] | None = None,
    inputs: dict | None = None,
) -> dict:
    """Seal and store one prediction. Returns the registration envelope.

    ``historical=True`` exists only for clearly labelled fixtures (the Phase 1
    contract's ``post_hoc`` path). It requires ``method='historical_fixture'``
    so a retrospective entry can never be mistaken for a pre-run prediction.
    """
    if method not in METHODS:
        raise PredictionError("method", f"must be one of {list(METHODS)}")
    if historical and method != "historical_fixture":
        raise PredictionError(
            "method", "historical registrations must use method='historical_fixture'"
        )
    if predicted_direction not in PREDICTED_DIRECTIONS:
        raise PredictionError(
            "predicted_direction", f"must be one of {list(PREDICTED_DIRECTIONS)}"
        )
    if confidence not in CONFIDENCES:
        raise PredictionError("confidence", f"must be one of {list(CONFIDENCES)}")
    if not isinstance(predicted_mechanisms, dict) or not all(
        isinstance(key, str) for key in predicted_mechanisms
    ):
        raise PredictionError("predicted_mechanisms", "must be an object with string keys")
    if not isinstance(confidence_basis, str) or not confidence_basis.strip():
        raise PredictionError("confidence_basis", "must be a non-empty string")
    if not isinstance(registered_by, str) or not registered_by.strip():
        raise PredictionError("registered_by", "must be a non-empty string")
    if predicted_steady_ms is not None and (
        not is_finite_number(predicted_steady_ms) or predicted_steady_ms <= 0
    ):
        raise PredictionError("predicted_steady_ms", "must be a positive finite number or null")

    cleaned_target = _validated_target(target)
    timestamp = registered_at or _now()
    if _parse(timestamp) is None:
        raise PredictionError("registered_at", "must be an ISO-8601 timestamp")
    _refuse_named_experiment(cleaned_target, historical)

    identity_result = identity.installation_identity()
    cleaned_target.setdefault("installation_id", identity_result.get("installation_id"))

    key = _target_key(cleaned_target)
    if not historical:
        existing = store.find_unevaluated_prediction(key, method)
        if existing is not None:
            raise PredictionError(
                "target",
                f"an unevaluated {method} prediction already exists for this target "
                f"({existing['prediction_id']})",
            )

    prediction = Prediction(
        prediction_id=str(uuid.uuid4()),
        target=cleaned_target,
        predicted_direction=predicted_direction,
        predicted_mechanisms=dict(predicted_mechanisms),
        confidence=confidence,
        confidence_basis=confidence_basis,
        registered_at=timestamp,
        registered_by=registered_by,
        predicted_steady_ms=predicted_steady_ms,
    )
    registration = {
        "schema": PREDICTION_SCHEMA,
        "prediction": prediction.as_dict(),
        "context": {
            "method": method,
            "rules_hash": prediction_rules_hash(),
            "historical_label": bool(historical),
            "installation_id": identity_result.get("installation_id"),
            "hardware_fingerprint": cleaned_target.get("hardware_fingerprint"),
            "limitations": list(limitations or []),
            "inputs": dict(inputs or {}),
            "target_key": key,
        },
    }
    registration["registration_id"] = store.save_prediction(registration, target_key=key)
    return registration


def load_prediction(prediction_id: str) -> dict:
    record = store.get_prediction(prediction_id)
    if record is None:
        raise PredictionError("prediction_id", f"no prediction {prediction_id} in the store")
    return record


def list_predictions() -> list[dict]:
    return store.list_predictions()
