"""resource_pressure: what did the compiled kernel require?

Triton reports the most recently compiled variant for a kernel name, not the
variant for the configuration that was measured. Without a matched
configuration the register and shared-memory numbers describe *a* compiled
variant, so the cause cannot be verified merely because metadata exists.
"""

from __future__ import annotations

from fable.explanation.analyzers.base import AnalysisContext, Assessment
from fable.explanation.counter_tests import for_cause

REQUIRED_FACTS = ("n_regs", "n_spills", "shared_memory_bytes", "num_warps")


def assess(ctx: AnalysisContext, path: str) -> Assessment | None:
    if path != ctx.loaded.primary_path:
        return Assessment(
            cause_id="resource_pressure",
            title="Resource pressure",
            claim="What did the kernels of this path require?",
            subject_path=path,
            evidence=[],
            source="strategy evidence",
            limitations=["compiler metadata was captured for the primary strategy only"],
            missing_evidence=["compiler metadata captured for this strategy's compiled variant"],
            counter_test=for_cause("resource_pressure"),
        )

    correspondence = ctx.value("config_correspondence")
    metadata_present = ctx.present("n_regs", "n_spills", "shared_memory_bytes")
    if not metadata_present:
        return Assessment(
            cause_id="resource_pressure",
            title="Resource pressure",
            claim="What registers, spills and shared memory did the compiled kernel require?",
            subject_path=path,
            evidence=list(REQUIRED_FACTS) + ["config_correspondence"],
            source="strategy evidence: compiled metadata",
            limitations=["Triton reported no compiled metadata for this kernel"],
            missing_evidence=["register, spill and shared-memory counts for the compiled variant"],
            counter_test=for_cause("resource_pressure"),
        )

    detail = (
        f"n_regs={ctx.value('n_regs')}, n_spills={ctx.value('n_spills')}, "
        f"shared_memory_bytes={ctx.value('shared_memory_bytes')}"
    )
    if correspondence != "verified":
        return Assessment(
            cause_id="resource_pressure",
            title="Resource pressure",
            claim=(
                "Compiled metadata exists, but it cannot be tied to the configuration that was "
                "measured, so it is not evidence about this run's kernel."
            ),
            subject_path=path,
            evidence=list(REQUIRED_FACTS) + ["config_correspondence"],
            calculation=detail,
            source="strategy evidence: compiled metadata",
            limitations=[
                "Triton exposes the last compiled variant per kernel name",
                "configuration-to-variant correspondence is unverified, so metadata is not attributed",
            ],
            missing_evidence=["compiled metadata matched to the measured configuration"],
            counter_test=for_cause("resource_pressure"),
        )

    return Assessment(
        cause_id="resource_pressure",
        title="Resource pressure",
        claim="The compiled variant matched to this configuration required the recorded resources.",
        subject_path=path,
        evidence=list(REQUIRED_FACTS) + ["config_correspondence"],
        calculation=detail,
        source="strategy evidence: compiled metadata",
        limitations=["resource use alone does not establish achieved occupancy"],
        attribution="not_isolated",
        counter_test=for_cause("resource_pressure"),
        allow_verified=True,
    )
