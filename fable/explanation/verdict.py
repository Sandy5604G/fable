"""The record-level verdict.

The verdict names the comparison that leads, states what evidence supports it,
and refuses a performance claim when the baseline is flagged anomalous or the
candidate failed correctness. It may only cite causes that are verified or
inferred — the validator enforces that rule.
"""

from __future__ import annotations

from fable.explanation.evidence_loader import PATH_LABEL, LoadedExperiment
from fable.explanation.schema import CAUSE_IDS

CLASS_LABEL = {
    "candidate_faster": "candidate faster",
    "candidate_slower": "candidate slower",
    "parity": "parity",
    "inconclusive": "inconclusive",
}


def _supported(causes) -> list[tuple[str, str]]:
    strongest = {}
    for cause in causes:
        if cause.status in ("verified", "inferred"):
            current = strongest.get(cause.cause_id)
            if current != "verified":
                strongest[cause.cause_id] = cause.status
    return [(cid, strongest[cid]) for cid in CAUSE_IDS if cid in strongest]


def build_verdict(
    loaded: LoadedExperiment,
    comparisons: list[dict],
    causes,
    *,
    baseline_anomalous: bool,
    correctness_ok: bool | None,
) -> dict:
    primary = loaded.primary_path
    primary_comparison = next(
        (item for item in comparisons if item["candidate_path"] == primary), None
    )

    if baseline_anomalous or correctness_ok is False or primary_comparison is None:
        verdict_class = "inconclusive"
    else:
        verdict_class = primary_comparison["class"]

    parts: list[str] = []
    if comparisons:
        measured = "; ".join(
            f"{PATH_LABEL[item['candidate_path']]} {item['ratio']:.2f}x "
            f"({CLASS_LABEL[item['class']]})"
            for item in comparisons
        )
        parts.append(f"Against PyTorch eager on the recorded run: {measured}.")
    else:
        parts.append("No candidate path was measured against PyTorch on this run.")

    if baseline_anomalous:
        flag = next(f for f in loaded.quality_flags if f.get("code") == "baseline_suspect")
        ratio = flag.get("ratio_vs_group_median")
        ratio_text = (
            f"{ratio:.1f}x the group median"
            if isinstance(ratio, (int, float))
            else "far above the group median"
        )
        parts.append(
            f"The baseline is flagged anomalous ({flag.get('rule')}: {ratio_text}), "
            "so this record makes no performance claim."
        )
    if correctness_ok is False:
        parts.append("Correctness failed, so no optimization claim is made.")

    supported = _supported(causes)
    if supported:
        parts.append(
            "Evidence supports: "
            + ", ".join(f"{cid} ({status})" for cid, status in supported)
            + "."
        )
        if any(status == "verified" for _, status in supported):
            parts.append(
                "A verified cause establishes its named facts; none is isolated as the cause "
                "of the difference."
            )
    if not any(status == "verified" for _, status in supported):
        parts.append("No cause is verified for this record.")

    references = [cid for cid, _ in supported]
    dispersion = (
        primary_comparison["dispersion"] if primary_comparison is not None else "insufficient_samples"
    )
    return {
        "class": verdict_class,
        "text": " ".join(parts),
        "references": references,
        "primary_candidate": primary,
        "parity_rule": (
            "p10_p90_interval_overlap"
            if dispersion == "p10_p90_interval"
            else "median_band_0.02_without_samples"
        ),
    }
