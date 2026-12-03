"""The eight cause analyzers, in the order of ``schema.CAUSE_IDS``.

``run`` walks the measured paths in a fixed order and returns causes plus the
omissions recorded for causes that do not apply. Every analyzer receives the
same context, so no analyzer can consult a fact another one did not see.
"""

from __future__ import annotations

from fable.explanation.analyzers import (
    achieved_occupancy,
    cache_behaviour,
    intermediate_traffic,
    launch_geometry,
    launch_overhead,
    precision_mode,
    projection_recomputation,
    resource_pressure,
)
from fable.explanation.analyzers.base import AnalysisContext, Assessment
from fable.explanation.classifier import classify
from fable.explanation.evidence_loader import LoadedExperiment
from fable.explanation.schema import CAUSE_IDS
from fable.explanation.validate import ExplanationError

ANALYZERS = {
    "launch_geometry": launch_geometry.assess,
    "projection_recomputation": projection_recomputation.assess,
    "intermediate_traffic": intermediate_traffic.assess,
    "resource_pressure": resource_pressure.assess,
    "achieved_occupancy": achieved_occupancy.assess,
    "launch_overhead": launch_overhead.assess,
    "precision_mode": precision_mode.assess,
    "cache_behaviour": cache_behaviour.assess,
}
SUBJECT_PATHS = ("fused_single", "block_pipeline")


def run(
    loaded: LoadedExperiment,
    facts: dict,
    *,
    correctness_ok: bool | None,
) -> tuple[list, list[dict]]:
    if set(ANALYZERS) != set(CAUSE_IDS):
        raise ExplanationError("analyzers", "the analyzer registry does not cover CAUSE_IDS")

    ctx = AnalysisContext(loaded=loaded, facts=facts)
    causes: list = []
    omitted: list[dict] = []
    for path in SUBJECT_PATHS:
        row = loaded.paths.get(path)
        if row is None or not row.available:
            continue
        for cause_id in CAUSE_IDS:
            assessment: Assessment | None = ANALYZERS[cause_id](ctx, path)
            if assessment is None:
                omitted.append(
                    {"cause_id": cause_id, "subject_path": path, "reason": "not_applicable"}
                )
                continue
            causes.append(classify(assessment, facts, correctness_ok=correctness_ok))
    return causes, omitted
