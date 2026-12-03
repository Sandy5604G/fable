"""Experiment Atlas: discover stored experiments without reading the database.

Search is a pure filter over :func:`fable.research.index.build_index` entries,
so the Atlas never becomes a second source of truth. Anomalous baselines stay
discoverable; they are labelled rather than hidden.
"""

from __future__ import annotations

from fable.research.index import ATLAS_SCHEMA, build_index, exclusion_summary, has_anomaly

_CONFIG_FILTERS = {
    "block_m": "BLOCK_M",
    "block_n": "BLOCK_N",
    "warps": "num_warps",
    "stages": "num_stages",
}


def _matches(entry: dict, filters: dict) -> bool:
    dims = entry.get("dims") or {}
    config = entry.get("config") or {}
    hardware = entry.get("hardware") or {}
    performance = entry.get("performance") or {}
    explanation = entry.get("explanation") or {}

    for axis in ("M", "K", "H", "N"):
        wanted = filters.get(axis.lower())
        if wanted is not None and dims.get(axis) != wanted:
            return False
    for name in ("activation", "gated", "kernel", "dtype", "kind"):
        wanted = filters.get(name)
        if wanted is not None and entry.get(name) != wanted:
            return False
    for name, column in _CONFIG_FILTERS.items():
        wanted = filters.get(name)
        if wanted is not None and config.get(column) != wanted:
            return False
    for name in ("gpu", "sm_count", "fingerprint", "compute_capability"):
        wanted = filters.get(name)
        if wanted is None:
            continue
        key = {"gpu": "gpu_name", "sm_count": "gpu_multiprocessor_count",
               "fingerprint": "hardware_fingerprint"}.get(name, name)
        if hardware.get(key) != wanted:
            return False
    strategy = filters.get("strategy")
    if strategy is not None and performance.get("candidate_strategy") != strategy:
        return False
    correctness = filters.get("correctness")
    if correctness is not None and (entry.get("correctness") or {}).get("status") != correctness:
        return False

    ratio = performance.get("ratio")
    if filters.get("min_ratio") is not None and (ratio is None or ratio < filters["min_ratio"]):
        return False
    if filters.get("max_ratio") is not None and (ratio is None or ratio > filters["max_ratio"]):
        return False

    cause = filters.get("cause")
    if cause is not None:
        causes = explanation.get("causes") or []
        status = filters.get("cause_status")
        if not any(
            c.get("cause_id") == cause and (status is None or c.get("status") == status)
            for c in causes
        ):
            return False

    method = filters.get("prediction_method")
    agreement = filters.get("prediction_agreement")
    if method is not None or agreement is not None:
        predictions = entry.get("predictions") or []
        if not any(
            (method is None or item.get("method") == method)
            and (agreement is None or item.get("agreement") == agreement)
            for item in predictions
        ):
            return False

    quality = filters.get("quality")
    if quality == "clean" and has_anomaly(entry):
        return False
    if quality == "flagged" and not has_anomaly(entry):
        return False
    if quality not in (None, "clean", "flagged") and quality not in entry.get("flag_codes", []):
        return False
    return True


def search(entries: list[dict], **filters) -> dict:
    """Filter indexed experiments. Unknown filter names are rejected."""
    allowed = {
        "m", "k", "h", "n", "activation", "gated", "kernel", "dtype", "kind",
        "block_m", "block_n", "warps", "stages", "gpu", "sm_count", "fingerprint",
        "compute_capability", "strategy", "correctness", "min_ratio", "max_ratio",
        "cause", "cause_status", "prediction_method", "prediction_agreement", "quality",
    }
    unknown = sorted(set(filters) - allowed)
    if unknown:
        raise ValueError(f"unknown Atlas filters: {unknown}")
    active = {key: value for key, value in filters.items() if value is not None}
    matched = [entry for entry in entries if _matches(entry, active)]
    return {
        "schema": ATLAS_SCHEMA,
        "filters": active,
        "n": len(matched),
        "total": len(entries),
        "excluded_by_filter": len(entries) - len(matched),
        "entries": matched,
    }


def overview(entries: list[dict]) -> dict:
    """Catalogue-wide counts, with quality exclusions shown beside them."""
    by_kernel: dict[str, int] = {}
    by_correctness: dict[str, int] = {}
    fingerprints = set()
    for entry in entries:
        by_kernel[entry.get("kernel")] = by_kernel.get(entry.get("kernel"), 0) + 1
        status = (entry.get("correctness") or {}).get("status")
        by_correctness[status] = by_correctness.get(status, 0) + 1
        fingerprint = (entry.get("hardware") or {}).get("hardware_fingerprint") or "unknown"
        fingerprints.add(fingerprint)
    return {
        "schema": ATLAS_SCHEMA,
        "experiments": len(entries),
        "by_kernel": by_kernel,
        "by_correctness": by_correctness,
        "hardware_groups": len(fingerprints),
        "exclusions": exclusion_summary(entries),
        "flagged": [e["experiment_id"] for e in entries if has_anomaly(e)],
    }


def atlas(**filters) -> dict:
    """Convenience: build the index, then search it."""
    return search(build_index(), **filters)
