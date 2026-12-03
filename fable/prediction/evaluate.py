"""Evaluate a registered prediction against the run it targeted.

Direction, magnitude and mechanism agreement are reported separately, because a
prediction can call the direction right and the magnitude or the cause wrong.
Only a pre-run prediction whose actual comparison is conclusive and correct can
count as a directional hit; everything else is recorded and excluded with a
reason.

The evaluator's only use of a Phase 3 explanation is to check whether a
predicted mechanism received supporting evidence after the run. Explanations
never feed back into a prediction.
"""

from __future__ import annotations

import uuid
from datetime import datetime, timezone

from fable import store
from fable.explanation.engine import explain_experiment
from fable.explanation.models import Evaluation
from fable.explanation.schema import CAUSE_IDS, is_finite_number
from fable.explanation.validate import ExplanationError
from fable.prediction.errors import PredictionError
from fable.prediction.schema import (
    EVALUATION_SCHEMA,
    PREDICTION_MODEL_VERSION,
)
from fable.prediction.temporal import classify_temporal

_ACTUAL = {
    "candidate_faster": "faster",
    "candidate_slower": "slower",
    "parity": "parity",
    "inconclusive": None,
}
_AXES = ("M", "K", "H", "N")


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _evaluation_id(prediction_id: str, experiment_id: int) -> str:
    return str(
        uuid.uuid5(uuid.NAMESPACE_URL, f"fable.prediction.evaluation/{prediction_id}|{experiment_id}")
    )


def _check_compatibility(prediction: dict, row: dict) -> dict:
    target = prediction["target"]
    workload = row.get("workload") or {}
    dims = workload.get("dims") or {}
    mismatched = [axis for axis in _AXES if dims.get(axis) != target[axis]]
    if mismatched:
        raise PredictionError(
            "target",
            f"experiment {row['id']} has different dimensions for {mismatched}; "
            "a prediction is evaluated only against its own workload",
        )
    if target.get("kernel") and row.get("kernel") != target.get("kernel"):
        raise PredictionError(
            "target.kernel",
            f"target kernel {target['kernel']!r} but experiment {row['id']} is {row.get('kernel')!r}",
        )
    environment = row.get("environment") or {}
    target_dtype = target.get("dtype")
    if target_dtype and workload.get("dtype") != target_dtype:
        raise PredictionError(
            "target.dtype",
            f"target dtype {target_dtype!r} but experiment {row['id']} recorded {workload.get('dtype')!r}",
        )
    target_fingerprint = target.get("hardware_fingerprint")
    recorded_fingerprint = environment.get("hardware_fingerprint")
    if target_fingerprint and recorded_fingerprint and target_fingerprint != recorded_fingerprint:
        raise PredictionError(
            "target.hardware_fingerprint",
            "hardware mismatch: the prediction names a different hardware fingerprint",
        )
    if target_fingerprint and recorded_fingerprint:
        hardware = "match"
    else:
        hardware = "unverified"
    target_installation = target.get("installation_id")
    recorded_installation = environment.get("installation_id")
    if target_installation and recorded_installation:
        installation = "match" if target_installation == recorded_installation else "different_installation"
    else:
        installation = "unverified"
    return {"hardware_comparison": hardware, "installation_comparison": installation}


def evaluate_prediction(prediction_id: str, experiment_id: int) -> dict:
    """Evaluate once, against one stored experiment. Returns the stored payload."""
    record = store.get_prediction(prediction_id)
    if record is None:
        raise PredictionError("prediction_id", f"no prediction {prediction_id} in the store")
    if store.get_evaluation(prediction_id) is not None:
        raise PredictionError(
            "prediction_id", "this prediction already has an evaluation; evaluations are single-use"
        )
    row = store.get_experiment(int(experiment_id))
    if row is None:
        raise PredictionError("experiment_id", f"no experiment {experiment_id} in the store")
    if not is_finite_number((row.get("result") or {}).get("baseline_median_ms")):
        raise PredictionError(
            "experiment_id",
            f"experiment {experiment_id} stores no measured baseline; a prediction is evaluated "
            "only against a run that measured the strategy it names",
        )

    registration = record["registration"]
    prediction = registration["prediction"]
    strategy = prediction["target"]["strategy"]
    compatibility = _check_compatibility(prediction, row)
    try:
        explanation = explain_experiment(int(experiment_id))
    except ExplanationError as exc:
        raise PredictionError("experiment_id", f"experiment is outside the explanation contract: {exc}") from exc

    comparison = next(
        (item for item in explanation["comparisons"] if item["candidate_path"] == strategy),
        None,
    )
    if comparison is None:
        raise PredictionError(
            "target.strategy",
            f"{strategy} was not measured in experiment {experiment_id}",
        )

    temporal = classify_temporal(prediction["registered_at"], row["created_at"])
    # The server recorded when the row was inserted. If that moment already fell
    # after the run started, a caller-supplied earlier timestamp cannot make the
    # prediction pre-run.
    if classify_temporal(record["created_at"], row["created_at"]) == "post_hoc":
        temporal = "post_hoc"
    correctness = comparison.get("correctness")
    actual_direction = _ACTUAL.get(comparison["class"])

    excluded = None
    if temporal == "post_hoc":
        excluded = "post_hoc"
    elif temporal == "timing_unverified":
        excluded = "timing_unverified"
    elif correctness is False:
        excluded = "correctness_failed"
    elif actual_direction is None:
        excluded = "inconclusive_actual"
    elif prediction["predicted_direction"] == "uncertain":
        excluded = "uncertain_prediction"

    if excluded in (None, "uncertain_prediction"):
        agreement = (
            "not_evaluable"
            if excluded == "uncertain_prediction"
            else "match"
            if prediction["predicted_direction"] == actual_direction
            else "mismatch"
        )
    else:
        agreement = "not_evaluable"

    predicted_ms = prediction.get("predicted_steady_ms")
    actual_ms = comparison.get("candidate_median_ms")
    if is_finite_number(predicted_ms) and is_finite_number(actual_ms) and actual_ms > 0:
        ratio_error = abs(predicted_ms - actual_ms) / actual_ms
        magnitude_evaluated = True
        magnitude_reason = None
    else:
        ratio_error = None
        magnitude_evaluated = False
        magnitude_reason = (
            "the prediction stated no steady-state latency"
            if predicted_ms is None
            else "the experiment stored no candidate median"
        )

    causes = {(c["cause_id"], c["subject_path"]): c for c in explanation["causes"]}
    omitted = {
        (o["cause_id"], o["subject_path"]) for o in explanation["omitted_causes"]
    }
    mechanisms = []
    for mechanism_id, assumption in sorted(prediction["predicted_mechanisms"].items()):
        if mechanism_id not in CAUSE_IDS:
            mechanisms.append(
                {
                    "mechanism_id": mechanism_id,
                    "supported": None,
                    "cause_status": None,
                    "reason": "not a Phase 1 cause id; no cause status exists to check",
                }
            )
            continue
        cause = causes.get((mechanism_id, strategy))
        if cause is None and (mechanism_id, strategy) in omitted:
            mechanisms.append(
                {
                    "mechanism_id": mechanism_id,
                    "supported": False,
                    "cause_status": "not_applicable",
                    "reason": "the cause is not applicable on this path",
                }
            )
        elif cause is None:
            mechanisms.append(
                {
                    "mechanism_id": mechanism_id,
                    "supported": False,
                    "cause_status": "not_present",
                    "reason": "the explanation evaluated no such cause for this path",
                }
            )
        else:
            supported = cause["status"] in ("verified", "inferred")
            mechanisms.append(
                {
                    "mechanism_id": mechanism_id,
                    "supported": supported,
                    "cause_status": cause["status"],
                    "reason": (
                        f"cause status is {cause['status']}; "
                        + ("supporting evidence exists" if supported else "it is not supported by evidence")
                    ),
                    "assumption": assumption,
                }
            )

    evaluable = [m["supported"] for m in mechanisms if m["supported"] is not None]
    if not evaluable:
        cause_agreement = "not_evaluable"
    elif all(evaluable):
        cause_agreement = "supported"
    else:
        cause_agreement = "not_evaluable"

    phase1 = None
    if temporal != "timing_unverified":
        phase1 = Evaluation(
            evaluation_id=_evaluation_id(prediction["prediction_id"], int(experiment_id)),
            prediction_id=prediction["prediction_id"],
            experiment_id=int(experiment_id),
            direction_agreement=agreement,
            mechanism_agreement=[dict(m) for m in mechanisms],
            cause_agreement=cause_agreement,
            unknown_handling=(
                "correctly_abstained"
                if prediction["predicted_direction"] == "uncertain"
                else "not_applicable"
            ),
            post_hoc=temporal == "post_hoc",
            ratio_error=ratio_error,
            evaluated_at=_now(),
            evaluator_version=PREDICTION_MODEL_VERSION,
        ).as_dict()

    evaluation = {
        "schema": EVALUATION_SCHEMA,
        "evaluation_id": _evaluation_id(prediction["prediction_id"], int(experiment_id)),
        "prediction_id": prediction["prediction_id"],
        "experiment_id": int(experiment_id),
        "prediction_hash": prediction["hash"],
        "temporal_classification": temporal,
        "post_hoc": temporal == "post_hoc",
        "scorable": excluded is None,
        "excluded_reason": excluded,
        "direction": {
            "predicted": prediction["predicted_direction"],
            "actual": actual_direction,
            "agreement": agreement,
            "reason": (
                "excluded: " + excluded
                if excluded
                else "predicted and actual directions agree"
                if agreement == "match"
                else "predicted and actual directions differ"
            ),
        },
        "magnitude": {
            "predicted_steady_ms": predicted_ms,
            "actual_median_ms": actual_ms,
            "ratio_error": ratio_error,
            "evaluated": magnitude_evaluated,
            "reason": magnitude_reason,
        },
        "mechanisms": mechanisms,
        "cause_agreement": cause_agreement,
        "unknown_handling": (
            "correctly_abstained"
            if prediction["predicted_direction"] == "uncertain"
            else "not_applicable"
        ),
        "confidence": prediction["confidence"],
        "correctness_ok": correctness,
        "hardware_comparison": compatibility["hardware_comparison"],
        "installation_comparison": compatibility["installation_comparison"],
        "phase1_evaluation": phase1,
        "evaluated_at": _now(),
        "evaluator_version": PREDICTION_MODEL_VERSION,
    }
    store.save_evaluation(evaluation)
    return evaluation


def explanation_entries(experiment_id: int) -> list[dict]:
    """Phase 1 ``predictions[]`` entries for one experiment.

    Only evaluations whose registration timestamp could be ordered against the
    run are attachable; a timing-unverified evaluation stays in the Phase 4
    store and is reported as excluded instead of being forced into the record.
    """
    entries = []
    for record in store.list_predictions():
        evaluation = store.get_evaluation(record["prediction_id"])
        if not evaluation or evaluation.get("experiment_id") != int(experiment_id):
            continue
        phase1 = evaluation.get("phase1_evaluation")
        if phase1 is None:
            continue
        entries.append(
            {"prediction": record["registration"]["prediction"], "evaluation": phase1}
        )
    return entries
