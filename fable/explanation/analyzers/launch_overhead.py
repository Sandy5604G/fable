"""launch_overhead: how much of the measured time is kernel-launch overhead?

FABLE times the first call (compilation included) and steady state. Neither
separates launch cost from execution, so no launch-overhead figure is claimed
until a dedicated measurement exists.
"""

from __future__ import annotations

from fable.explanation.analyzers.base import AnalysisContext, Assessment
from fable.explanation.counter_tests import for_cause


def assess(ctx: AnalysisContext, path: str) -> Assessment | None:
    if ctx.present("launch_overhead_ms"):
        return Assessment(
            cause_id="launch_overhead",
            title="Launch overhead",
            claim="A dedicated measurement recorded the launch overhead of this path.",
            subject_path=path,
            evidence=["launch_overhead_ms"],
            calculation=f"launch_overhead_ms = {ctx.value('launch_overhead_ms')}",
            source="launch microbenchmark",
            limitations=["launch cost scales with grid size and does not explain the remaining gap"],
            attribution="not_isolated",
            counter_test=for_cause("launch_overhead"),
            allow_verified=True,
        )

    # ``first_call_ms`` belongs to the primary path only; other paths cite their own key.
    if path == ctx.loaded.primary_path:
        evidence = ["first_call_ms"]
    else:
        evidence = ["block_first_call_ms"] if "block_first_call_ms" in ctx.facts else []
    return Assessment(
        cause_id="launch_overhead",
        title="Launch overhead",
        claim="How much of the measured time is kernel-launch overhead?",
        subject_path=path,
        evidence=evidence + ["launch_overhead_ms"],
        source="benchmark harness",
        limitations=[
            "first-call timing includes Triton compilation and cannot be decomposed into launch cost",
            "steady-state medians measure whole calls, not launch alone",
        ],
        missing_evidence=["a dedicated launch-overhead measurement"],
        counter_test=for_cause("launch_overhead"),
    )
