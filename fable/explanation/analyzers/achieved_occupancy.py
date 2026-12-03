"""achieved_occupancy: how much of the device was actually occupied?

Only a profiler counter measures achieved occupancy. Register and shared-memory
counts bound it but do not report it.
"""

from __future__ import annotations

from fable.explanation.analyzers.base import AnalysisContext, Assessment
from fable.explanation.counter_tests import for_cause


def assess(ctx: AnalysisContext, path: str) -> Assessment | None:
    if ctx.present("achieved_occupancy_pct"):
        return Assessment(
            cause_id="achieved_occupancy",
            title="Achieved occupancy",
            claim="The profiler recorded the achieved occupancy of this path.",
            subject_path=path,
            evidence=["achieved_occupancy_pct"],
            calculation=f"achieved_occupancy_pct = {ctx.value('achieved_occupancy_pct')}",
            source="profiler",
            limitations=["occupancy is a utilisation measure, not an attribution of the latency gap"],
            attribution="not_isolated",
            counter_test=for_cause("achieved_occupancy"),
            allow_verified=True,
        )
    return Assessment(
        cause_id="achieved_occupancy",
        title="Achieved occupancy",
        claim="How much of the device was actually occupied during execution?",
        subject_path=path,
        evidence=[],
        source="profiler",
        limitations=[
            "register and shared-memory counts cannot substitute for a measured occupancy",
            "no profiler measurement exists for this run",
        ],
        missing_evidence=["an achieved-occupancy counter from a hardware profiler"],
        counter_test=for_cause("achieved_occupancy"),
    )
