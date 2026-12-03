"""Phase 4: the prediction and evaluation engine.

Register a sealed prediction before a run, evaluate it once afterwards, and
report predictive reliability with sample counts. The Phase 1 ``Prediction``
and ``Evaluation`` objects remain the canonical records; this package adds the
append-only registry, temporal classification, staged predictors and metrics.
"""

from fable.prediction.errors import PredictionError
from fable.prediction.evaluate import evaluate_prediction, explanation_entries
from fable.prediction.metrics import prediction_metrics
from fable.prediction.registry import (
    list_predictions,
    load_prediction,
    register_prediction,
)
from fable.prediction.rules import predict_historical, predict_learned, predict_rules
from fable.prediction.schema import (
    EVALUATION_SCHEMA,
    LEARNED_MODEL,
    METRICS_SCHEMA,
    PREDICTION_MODEL_VERSION,
    PREDICTION_SCHEMA,
    prediction_rules_hash,
)
from fable.prediction.temporal import classify_temporal

__all__ = [
    "PREDICTION_SCHEMA",
    "EVALUATION_SCHEMA",
    "METRICS_SCHEMA",
    "PREDICTION_MODEL_VERSION",
    "LEARNED_MODEL",
    "prediction_rules_hash",
    "PredictionError",
    "classify_temporal",
    "register_prediction",
    "load_prediction",
    "list_predictions",
    "evaluate_prediction",
    "explanation_entries",
    "prediction_metrics",
    "predict_rules",
    "predict_historical",
    "predict_learned",
]
