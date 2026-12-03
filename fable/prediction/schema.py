"""Constants for the Phase 4 prediction layer.

Predictions reuse the Phase 1 ``Prediction`` object and its SHA-256 seal. This
module only adds what Phase 1 does not define: the registration envelope, the
three-way temporal classification, the Stage A rule table and the metric
thresholds. The rule table is hashed into every registration so a stored
prediction can be traced to the exact rules that produced it.
"""

from __future__ import annotations

from fable.explanation.schema import canonical_json, sha256_hex

PREDICTION_SCHEMA = "fable.prediction.registration/1"
EVALUATION_SCHEMA = "fable.prediction.evaluation/1"
METRICS_SCHEMA = "fable.prediction.metrics/1"
PREDICTION_MODEL_VERSION = "predict-1"

PREDICTED_DIRECTIONS = ("faster", "slower", "parity", "uncertain")
CONFIDENCES = ("low", "medium", "high")
METHODS = ("rules_v1", "historical_v1", "manual", "historical_fixture")
TEMPORAL_CLASSES = ("pre_run", "post_hoc", "timing_unverified")
CANDIDATE_STRATEGIES = ("fused_single", "block_pipeline")

EXCLUSIONS = (
    "post_hoc",
    "timing_unverified",
    "uncertain_prediction",
    "inconclusive_actual",
    "correctness_failed",
)

MIN_HISTORICAL_RUNS = 5
MIN_DIRECTIONAL_FOR_REPORT = 10

RULE_TABLE = (
    {
        "rule_id": "tile_recomputation",
        "applies_to": "fused_single",
        "inputs": ["M", "N", "config.BLOCK_N"],
        "limitations": [
            "Structural: the fused kernel recomputes its hidden projection once per N-tile; "
            "the rule names that mechanism but does not estimate its cost.",
            "A tile count above one does not establish that recomputation dominates runtime.",
        ],
    },
    {
        "rule_id": "grid_underfill",
        "applies_to": "fused_single",
        "inputs": ["M", "N", "config.BLOCK_M", "config.BLOCK_N", "gpu_multiprocessor_count"],
        "limitations": [
            "Programs below the multiprocessor count is a structural underfill signal; "
            "it is not a measured occupancy.",
            "The multiprocessor count is often absent from recorded runs, in which case "
            "the rule abstains instead of assuming typical hardware.",
        ],
    },
    {
        "rule_id": "materialised_traffic",
        "applies_to": "block_pipeline",
        "inputs": ["M", "K", "H", "N", "dtype"],
        "limitations": [
            "Materialising the hidden tensor adds traffic but removes recomputation; the net "
            "direction is not resolvable without profiling, so the rule predicts 'uncertain'.",
        ],
    },
)

THRESHOLDS = {
    "tile_recomputation_min_tiles": 2,
    "underfill_below_sm_count": True,
}

LEARNED_MODEL = {
    "available": False,
    "reason": (
        "Insufficient dataset. FABLE does not train a learned predictor until a large, "
        "diverse, trustworthy experiment set exists; the stored store does not meet that bar."
    ),
    "minimum_requirements": [
        "hundreds of evaluated pre-run predictions across several workloads",
        "more than one hardware fingerprint",
        "no shared installation for most records",
    ],
}

RULES = {
    "schema": PREDICTION_SCHEMA,
    "model_version": PREDICTION_MODEL_VERSION,
    "predicted_directions": list(PREDICTED_DIRECTIONS),
    "temporal_classes": list(TEMPORAL_CLASSES),
    "methods": list(METHODS),
    "rule_table": [dict(rule) for rule in RULE_TABLE],
    "thresholds": dict(THRESHOLDS),
    "min_historical_runs": MIN_HISTORICAL_RUNS,
}


def prediction_rules_hash() -> str:
    return sha256_hex(canonical_json(RULES))
