"""Normative constants for the explanation record (``fable.explanation/1``).

The gate table below is data, not prose: ``rules_hash()`` hashes it so a stored
record can be traced to the exact rules that produced its labels. Changing any
gate is a model-version change, never an in-place edit.
"""

from __future__ import annotations

import hashlib
import json
import math

SCHEMA_ID = "fable.explanation/1"
MODEL_VERSION = "explain-1"

FACT_LABELS = ("measured", "derived", "estimated", "unavailable")
CAUSE_STATUSES = ("verified", "inferred", "suspected", "unknown")
ATTRIBUTIONS = ("direct", "not_isolated")
COUNTER_TEST_STATUSES = ("not_run", "supporting", "contradicting", "inconclusive")
PATHS = ("pytorch_eager", "fused_single", "block_pipeline")
DIRECTIONS = ("faster", "parity", "slower")
VERDICT_CLASSES = ("candidate_faster", "candidate_slower", "parity", "inconclusive")
AGREEMENTS = ("match", "mismatch", "not_evaluable")
UNKNOWN_HANDLING = ("correctly_abstained", "overclaimed", "underclaimed", "not_applicable")
BASELINE_STABILITY = ("ok", "anomalous", "unknown")
GENERATION_MODES = ("live", "historical")

CAUSE_IDS = (
    "launch_geometry",
    "projection_recomputation",
    "intermediate_traffic",
    "resource_pressure",
    "achieved_occupancy",
    "launch_overhead",
    "precision_mode",
    "cache_behaviour",
)

# Every fact a cause must cite, and every cited fact must be measured/derived,
# before the label "verified" is allowed. Causes absent from this table can
# never be verified in model v1.
VERIFIED_REQUIREMENTS = {
    "launch_geometry": ("grid_x", "grid_y", "grid_programs", "sm_count", "block_m", "block_n"),
    "projection_recomputation": ("kernel_source_hash", "n_tiles", "block_n", "n"),
    "intermediate_traffic": ("profiler_traffic_bytes",),
    "resource_pressure": ("n_regs", "n_spills", "shared_memory_bytes", "num_warps"),
    "achieved_occupancy": ("achieved_occupancy_pct",),
    "launch_overhead": ("launch_overhead_ms",),
    "precision_mode": ("dtype", "kernel_source_hash"),
    "cache_behaviour": ("l2_hit_rate", "dram_throughput_pct"),
}

# Parity is pre-declared, never chosen after seeing a result.
PARITY_RULE = (
    "parity when the [p10, p90] steady-state intervals of baseline and candidate "
    "overlap; when fewer than 10 samples are stored, parity when the ratio lies in "
    "[0.98, 1.02] and the comparison is flagged dispersion=insufficient_samples"
)
PARITY_MEDIAN_BAND = 0.02
MIN_SAMPLES_FOR_INTERVAL = 10

RULES = {
    "schema": SCHEMA_ID,
    "model_version": MODEL_VERSION,
    "fact_labels": list(FACT_LABELS),
    "cause_statuses": list(CAUSE_STATUSES),
    "verified_requirements": {k: list(v) for k, v in VERIFIED_REQUIREMENTS.items()},
    "same_run_required": True,
    "contribution_forbidden": True,
    "parity_rule": PARITY_RULE,
    "historical_no_backfill": True,
}


def canonical_json(value) -> str:
    """Canonical serialization. Rejects NaN/Infinity rather than coercing them."""
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    )


def sha256_hex(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def rules_hash() -> str:
    return sha256_hex(canonical_json(RULES))


def prediction_hash(prediction: dict) -> str:
    """Hash every field except ``hash`` itself."""
    payload = {k: v for k, v in prediction.items() if k != "hash"}
    return sha256_hex(canonical_json(payload))


def is_finite_number(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)
