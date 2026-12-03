"""Cross-experiment comparison with visible inclusion rules.

Comparisons refuse to mix hardware environments or precision modes unless the
caller explicitly allows it. Baseline-suspect runs may be inspected but are
marked as not comparative evidence. Repeated runs stay distinct.
"""

from __future__ import annotations

import statistics

from fable.research.index import has_anomaly

COMPARISON_SCHEMA = "fable.research.comparison/1"
_COMPARE_FIELDS = (
    "kernel", "dtype", "dims.M", "dims.K", "dims.H", "dims.N",
    "config.BLOCK_M", "config.BLOCK_N", "config.num_warps", "config.num_stages",
    "hardware.hardware_fingerprint", "hardware.gpu_name",
)


def _value(entry: dict, path: str):
    node = entry
    for part in path.split("."):
        if not isinstance(node, dict):
            return None
        node = node.get(part)
    return node


def _repeated_runs(selected: list[dict]) -> list[dict]:
    groups: dict[tuple, list[int]] = {}
    for entry in selected:
        key = (
            entry.get("kernel"),
            entry.get("dtype"),
            tuple((entry.get("dims") or {}).get(axis) for axis in ("M", "K", "H", "N")),
            tuple(sorted((entry.get("config") or {}).items())),
            (entry.get("hardware") or {}).get("hardware_fingerprint"),
        )
        groups.setdefault(key, []).append(entry["experiment_id"])
    return [
        {"experiment_ids": ids}
        for ids in groups.values()
        if len(ids) > 1
    ]


def compare(entries: list[dict], experiment_ids: list[int], *,
            allow_mixed_hardware: bool = False,
            allow_mixed_precision: bool = False) -> dict:
    by_id = {entry["experiment_id"]: entry for entry in entries}
    missing = [i for i in experiment_ids if i not in by_id]
    if missing:
        raise ValueError(f"experiments not in the store: {missing}")
    if len(set(experiment_ids)) < 2:
        raise ValueError("a comparison needs at least two distinct experiments")
    selected = [by_id[i] for i in experiment_ids]

    fingerprints = {(e.get("hardware") or {}).get("hardware_fingerprint") for e in selected}
    dtypes = {e.get("dtype") for e in selected}
    refusals = []
    if len(fingerprints) > 1 and not allow_mixed_hardware:
        refusals.append(
            {
                "reason": "hardware",
                "values": sorted("unknown" if f is None else f for f in fingerprints),
                "note": "separate hardware environments by default; pass allow_mixed_hardware to inspect them side by side",
            }
        )
    if len(dtypes) > 1 and not allow_mixed_precision:
        refusals.append(
            {
                "reason": "precision",
                "values": sorted(str(d) for d in dtypes),
                "note": "incompatible precision modes are not treated as equivalent; pass allow_mixed_precision to inspect them side by side",
            }
        )

    flagged = [e["experiment_id"] for e in selected if has_anomaly(e)]
    unmeasured = [
        e["experiment_id"]
        for e in selected
        if (e.get("performance") or {}).get("ratio") is None
    ]
    limitations = []
    if flagged:
        limitations.append(
            f"baseline-suspect experiments {flagged} are shown but their ratios are not comparative evidence"
        )
    if unmeasured:
        limitations.append(f"experiments {unmeasured} store no measurable ratio and cannot enter aggregates")
    limitations.append("repeated runs of one configuration are preserved as separate experiments")

    rows = []
    for entry in selected:
        performance = entry.get("performance") or {}
        rows.append(
            {
                "experiment_id": entry["experiment_id"],
                "kernel": entry.get("kernel"),
                "dims": entry.get("dims"),
                "dtype": entry.get("dtype"),
                "config": entry.get("config"),
                "hardware_fingerprint": (entry.get("hardware") or {}).get("hardware_fingerprint"),
                "gpu_name": (entry.get("hardware") or {}).get("gpu_name"),
                "strategy": performance.get("candidate_strategy"),
                "baseline_median_ms": performance.get("baseline_median_ms"),
                "candidate_median_ms": performance.get("candidate_median_ms"),
                "ratio": performance.get("ratio"),
                "samples_n": performance.get("samples_n"),
                "correctness": (entry.get("correctness") or {}).get("status"),
                "quality_flags": entry.get("flag_codes"),
                "explanation_class": (entry.get("explanation") or {}).get("comparison_class"),
            }
        )

    differences = {}
    for field in _COMPARE_FIELDS:
        values = {str(entry["experiment_id"]): _value(entry, field) for entry in selected}
        if len({repr(value) for value in values.values()}) > 1:
            differences[field] = values

    eligible = [
        e for e in selected
        if not has_anomaly(e) and (e.get("performance") or {}).get("ratio") is not None
    ]
    ratios = [e["performance"]["ratio"] for e in eligible]
    aggregates = {
        "n": len(ratios),
        "median_ratio": statistics.median(ratios) if ratios else None,
        "min_ratio": min(ratios) if ratios else None,
        "max_ratio": max(ratios) if ratios else None,
        "experiment_ids": [e["experiment_id"] for e in eligible],
    }

    return {
        "schema": COMPARISON_SCHEMA,
        "comparable": not refusals,
        "refusals": refusals,
        "experiment_ids": selected and [e["experiment_id"] for e in selected],
        "criteria": [
            "every experiment is compared as stored; no measurements are recomputed",
            "hardware environments are separated by fingerprint unless explicitly mixed",
            "precision modes are separated unless explicitly mixed",
            "baseline-suspect records are labelled and excluded from aggregates",
            "repeated runs remain distinct",
        ],
        "limitations": limitations,
        "experiments": rows,
        "differences": differences,
        "repeated_runs": _repeated_runs(selected),
        "aggregates": aggregates,
    }
