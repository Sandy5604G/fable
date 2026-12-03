"""Stage A (rule-based) and Stage B (historical) predictors.

Stage A reads only pre-run inputs: workload shape, candidate strategy, launch
configuration and the SM count when it is known. It never reads a measurement,
an experiment row or an explanation.

Stage B is allowed to read earlier runs, but only through the store, only for
comparable workload + hardware groups, and never for the experiment it is about
to predict (which does not exist yet). Stage C (learned models) is not started;
:data:`LEARNED_MODEL` records why.
"""

from __future__ import annotations

import math

from fable import store
from fable.explanation.schema import PARITY_MEDIAN_BAND
from fable.prediction.errors import PredictionError
from fable.prediction.schema import (
    LEARNED_MODEL,
    MIN_HISTORICAL_RUNS,
    RULE_TABLE,
    THRESHOLDS,
)

_RULES = {rule["rule_id"]: rule for rule in RULE_TABLE}
AXES = ("M", "K", "H", "N")


def _cdiv(a: int, b: int) -> int:
    return -(-int(a) // int(b))


def _config(target: dict) -> dict:
    config = target.get("config")
    return config if isinstance(config, dict) else {}


def predict_rules(*, target: dict, sm_count: int | None = None) -> dict:
    """Return a prediction spec derived from structure alone.

    The spec is deterministic: the same target and SM count produce the same
    direction, mechanism and basis.
    """
    strategy = target.get("strategy")
    if strategy not in ("fused_single", "block_pipeline"):
        raise PredictionError("target.strategy", "must name a candidate path")
    for axis in AXES:
        if not isinstance(target.get(axis), int):
            raise PredictionError(f"target.{axis}", "must be an integer")

    m, n = target["M"], target["N"]
    config = _config(target)
    block_n = config.get("BLOCK_N")
    block_m = config.get("BLOCK_M")

    if strategy == "block_pipeline":
        rule = _RULES["materialised_traffic"]
        return {
            "method": "rules_v1",
            "rule_id": rule["rule_id"],
            "predicted_direction": "uncertain",
            "predicted_mechanisms": {
                "intermediate_traffic": (
                    "the hidden projection is materialised once and re-read by the output "
                    "projection; the net cost against recomputation is unresolved"
                )
            },
            "predicted_steady_ms": None,
            "confidence": "low",
            "confidence_basis": (
                "structural tradeoff only: materialised traffic versus removed recomputation; "
                "no profiling evidence and no latency model"
            ),
            "inputs": {
                "M": m, "K": target["K"], "H": target["H"], "N": n,
                "dtype": target.get("dtype"),
            },
            "limitations": list(rule["limitations"]),
        }

    tiles = None
    if isinstance(block_n, int) and block_n > 0:
        tiles = _cdiv(n, block_n)
    programs = None
    if isinstance(block_m, int) and block_m > 0 and isinstance(block_n, int) and block_n > 0:
        programs = _cdiv(m, block_m) * _cdiv(n, block_n)

    mechanisms: dict[str, str] = {}
    reasons: list[str] = []
    rule_id = None
    if tiles is not None and tiles >= THRESHOLDS["tile_recomputation_min_tiles"]:
        rule_id = "tile_recomputation"
        mechanisms["projection_recomputation"] = (
            f"hidden projection recomputed across {tiles} N-tiles of BLOCK_N={block_n}"
        )
        reasons.append(f"the output spans {tiles} N-tiles, so the hidden projection is recomputed {tiles} times")
    if (
        THRESHOLDS["underfill_below_sm_count"]
        and programs is not None
        and isinstance(sm_count, int)
        and sm_count > 0
        and programs < sm_count
    ):
        rule_id = rule_id or "grid_underfill"
        mechanisms["launch_geometry"] = (
            f"{programs} grid programs against {sm_count} multiprocessors"
        )
        reasons.append(f"the launch covers {programs} of {sm_count} multiprocessors")

    if mechanisms:
        limitations = []
        for name in ("tile_recomputation", "grid_underfill"):
            if name in mechanisms or name == rule_id:
                limitations.extend(_RULES[name]["limitations"])
        return {
            "method": "rules_v1",
            "rule_id": rule_id,
            "predicted_direction": "slower",
            "predicted_mechanisms": mechanisms,
            "predicted_steady_ms": None,
            "confidence": "low",
            "confidence_basis": (
                "structural: " + "; ".join(reasons) + ". Direction only; no latency model."
            ),
            "inputs": {
                "M": m, "N": n,
                "BLOCK_M": block_m, "BLOCK_N": block_n,
                "gpu_multiprocessor_count": sm_count,
            },
            "limitations": list(dict.fromkeys(limitations)),
        }

    return {
        "method": "rules_v1",
        "rule_id": None,
        "predicted_direction": "uncertain",
        "predicted_mechanisms": {},
        "predicted_steady_ms": None,
        "confidence": "low",
        "confidence_basis": (
            "no structural penalty identified from the recorded shape and configuration; "
            "the rules do not predict a direction without one"
        ),
        "inputs": {"M": m, "N": n, "BLOCK_M": block_m, "BLOCK_N": block_n,
                   "gpu_multiprocessor_count": sm_count},
        "limitations": [
            "The absence of a structural penalty is not evidence of parity or speedup.",
        ],
    }


def predict_historical(*, target: dict, limit: int = 2000) -> dict:
    """Stage B: a direction from comparable earlier runs on the same hardware.

    Comparable means the same kernel, dims and dtype, an unflagged baseline, a
    recorded candidate median, and the same hardware fingerprint as the target.
    Below :data:`MIN_HISTORICAL_RUNS` rows the predictor reports unavailability
    instead of making a claim from a handful of runs.
    """
    strategy = target.get("strategy")
    if strategy not in ("fused_single", "block_pipeline"):
        raise PredictionError("target.strategy", "must name a candidate path")
    kernel = target.get("kernel") or "fused_mlp"
    dtype = target.get("dtype")
    fingerprint = target.get("hardware_fingerprint")
    if fingerprint is None:
        fingerprint = None  # the "unknown hardware" group

    ratios: list[float] = []
    experiment_ids: list[int] = []
    installations: set = set()
    for row in store.list_experiments(limit=limit, kind="optimize"):
        if row.get("kernel") != kernel:
            continue
        workload = row.get("workload") or {}
        dims = workload.get("dims") or {}
        if any(dims.get(axis) != target.get(axis) for axis in AXES):
            continue
        if dtype is not None and workload.get("dtype") != dtype:
            continue
        if any((flag or {}).get("code") == "baseline_suspect" for flag in row.get("quality_flags") or []):
            continue
        environment = row.get("environment") or {}
        if (environment.get("hardware_fingerprint") or None) != fingerprint:
            continue
        result = row.get("result") or {}
        baseline = result.get("baseline_median_ms")
        candidate = (result.get("strategies") or {}).get(
            "single_kernel" if strategy == "fused_single" else "block_pipeline"
        )
        if not all(isinstance(v, (int, float)) and math.isfinite(v) and v > 0 for v in (baseline, candidate)):
            continue
        ratios.append(float(baseline) / float(candidate))
        experiment_ids.append(row["id"])
        installations.add(environment.get("installation_id"))

    n = len(ratios)
    if n < MIN_HISTORICAL_RUNS:
        return {
            "method": "historical_v1",
            "available": False,
            "reason": (
                f"only {n} comparable run(s) in the "
                f"{'known' if fingerprint else 'unknown'} hardware group; "
                f"{MIN_HISTORICAL_RUNS} are required"
            ),
            "n": n,
            "experiment_ids": experiment_ids,
            "limitations": [
                "Comparable means same kernel, dims, dtype, hardware fingerprint and an "
                "unflagged baseline.",
            ],
        }

    median_ratio = sorted(ratios)[n // 2] if n % 2 else (
        sorted(ratios)[n // 2 - 1] + sorted(ratios)[n // 2]
    ) / 2
    if median_ratio > 1 + PARITY_MEDIAN_BAND:
        direction = "faster"
    elif median_ratio < 1 - PARITY_MEDIAN_BAND:
        direction = "slower"
    else:
        direction = "parity"
    return {
        "method": "historical_v1",
        "available": True,
        "rule_id": "historical_median_v1",
        "predicted_direction": direction,
        "median_ratio": median_ratio,
        "n": n,
        "experiment_ids": experiment_ids,
        "hardware_group": "known" if fingerprint else "unknown",
        "confidence": "low",
        "confidence_basis": (
            f"median baseline/candidate ratio {median_ratio:.3f} over {n} comparable runs "
            "stored on this installation set; parity band is the pre-declared "
            f"+/-{PARITY_MEDIAN_BAND:.0%}"
        ),
        "limitations": [
            "Uses stored steady-state medians only; no per-run sample dispersion is re-analysed.",
            "Groups by hardware fingerprint and excludes baseline_suspect records.",
            "The target experiment is not yet in the store, so it cannot leak into the group.",
        ],
    }


def predict_learned(*, target: dict) -> dict:
    """Stage C is deliberately not started."""
    raise PredictionError(
        "method", f"learned predictions are unavailable: {LEARNED_MODEL['reason']}"
    )
