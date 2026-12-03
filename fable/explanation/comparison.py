"""Strategy rows and baseline comparisons.

Performance comparisons use steady-state medians only; first-call timing never
enters a ratio. Classification follows the pre-declared parity rule from
``schema``:

* with at least ``MIN_SAMPLES_FOR_INTERVAL`` samples on both sides, parity when
  the [p10, p90] intervals of baseline and candidate overlap; otherwise the
  median decides the direction;
* with fewer samples (all historical records), parity when the ratio lies in
  ``[1 - PARITY_MEDIAN_BAND, 1 + PARITY_MEDIAN_BAND]`` and the comparison is
  flagged ``dispersion=insufficient_samples``.

Known correctness failure makes the comparison inconclusive: timing an
incorrect kernel says nothing about a valid optimization.
"""

from __future__ import annotations

from fable.explanation.evidence_loader import LoadedExperiment
from fable.explanation.schema import MIN_SAMPLES_FOR_INTERVAL, PARITY_MEDIAN_BAND

CANDIDATE_PATHS = ("fused_single", "block_pipeline")


def _class_for(ratio: float) -> str:
    if ratio > 1.0 + PARITY_MEDIAN_BAND:
        return "candidate_faster"
    if ratio < 1.0 - PARITY_MEDIAN_BAND:
        return "candidate_slower"
    return "parity"


def classify_ratio(ratio: float, baseline: dict, candidate: dict) -> tuple[str, list | None, str]:
    """Return (class, ratio interval or None, dispersion label)."""
    b10, b90 = baseline.get("p10_ms"), baseline.get("p90_ms")
    c10, c90 = candidate.get("p10_ms"), candidate.get("p90_ms")
    b_n, c_n = baseline.get("n") or 0, candidate.get("n") or 0
    enough = b_n >= MIN_SAMPLES_FOR_INTERVAL and c_n >= MIN_SAMPLES_FOR_INTERVAL
    if None not in (b10, b90, c10, c90) and enough and c90 > 0 and c10 > 0:
        spread = [b10 / c90, b90 / c10]
        overlap = max(b10, c10) <= min(b90, c90)
        if overlap:
            return "parity", spread, "p10_p90_interval"
        return (
            "candidate_faster" if ratio > 1.0 else "candidate_slower",
            spread,
            "p10_p90_interval",
        )
    return _class_for(ratio), None, "insufficient_samples"


def build_strategy_rows(loaded: LoadedExperiment) -> list[dict]:
    rows: list[dict] = []
    for path in ("pytorch_eager",) + CANDIDATE_PATHS:
        evidence = loaded.paths.get(path)
        if evidence is None:
            continue
        steady = evidence.steady
        correctness = None
        if path != "pytorch_eager" and evidence.correctness is not None:
            correctness = {
                "allclose": evidence.correctness.get("allclose"),
                "max_abs_error": evidence.correctness.get("max_abs_error"),
            }
        rows.append(
            {
                "path": path,
                "available": evidence.available,
                "first_call_ms": evidence.first_call_ms,
                "compile_cache_hit": (
                    "unknown" if evidence.first_call_ms is not None else None
                ),
                "steady": {
                    "median_ms": steady["median_ms"],
                    "p10_ms": steady["p10_ms"],
                    "p90_ms": steady["p90_ms"],
                    "n": steady["n"],
                },
                "correctness": correctness,
                "unavailability_reason": evidence.unavailability_reason,
            }
        )
    return rows


def build_comparisons(loaded: LoadedExperiment) -> tuple[list[dict], dict]:
    baseline = loaded.paths.get("pytorch_eager")
    comparisons: list[dict] = []
    dispersion_labels: set[str] = set()
    if baseline is None or not baseline.available:
        return comparisons, {"intervals": False, "dispersion": "insufficient_samples"}

    for path in CANDIDATE_PATHS:
        candidate = loaded.paths.get(path)
        if candidate is None or not candidate.available:
            continue
        ratio = baseline.steady["median_ms"] / candidate.steady["median_ms"]
        cls, spread, dispersion = classify_ratio(ratio, baseline.steady, candidate.steady)
        correctness = (
            candidate.correctness.get("allclose") if candidate.correctness is not None else None
        )
        if correctness is False:
            cls = "inconclusive"
        dispersion_labels.add(dispersion)
        comparisons.append(
            {
                "baseline_path": "pytorch_eager",
                "candidate_path": path,
                "baseline_median_ms": baseline.steady["median_ms"],
                "candidate_median_ms": candidate.steady["median_ms"],
                "ratio": ratio,
                "ratio_p10_p90": spread,
                "ratio_source": "steady_only",
                "dispersion": dispersion,
                "class": cls,
                "correctness": correctness,
            }
        )
    intervals = any(comparison["dispersion"] == "p10_p90_interval" for comparison in comparisons)
    return comparisons, {
        "intervals": intervals,
        "dispersion": "p10_p90_interval" if intervals else "insufficient_samples",
    }
