"""launch_geometry: does the launch cover the device?

Grid size is arithmetic from the recorded shape and block sizes. The SM count
is a hardware measurement recorded with the run. Even together they do not
measure achieved occupancy: programs per SM is a launch-side ratio, not a
resident-warp count.
"""

from __future__ import annotations

from fable.explanation.analyzers.base import AnalysisContext, Assessment
from fable.explanation.counter_tests import for_cause


def assess(ctx: AnalysisContext, path: str) -> Assessment | None:
    if path != "fused_single":
        return Assessment(
            cause_id="launch_geometry",
            title="Launch geometry",
            claim="Do the block-pipeline launches provide enough parallel work?",
            subject_path=path,
            evidence=[],
            source="strategy evidence",
            limitations=["the block pipeline issues several kernels whose grids were not recorded"],
            missing_evidence=["the per-kernel grid of the block-pipeline launches"],
            counter_test=for_cause("launch_geometry"),
        )

    programs = ctx.value("grid_programs")
    grid_x, grid_y = ctx.value("grid_x"), ctx.value("grid_y")
    sm_count = ctx.value("sm_count")
    if programs is None or grid_x is None or grid_y is None:
        return Assessment(
            cause_id="launch_geometry",
            title="Launch geometry",
            claim="Does the single kernel launch enough programs to fill the device?",
            subject_path=path,
            evidence=["grid_x", "grid_y", "grid_programs", "sm_count", "block_m", "block_n"],
            source="strategy evidence: geometry",
            limitations=["the launch grid was not recorded or cannot be derived for this run"],
            missing_evidence=["the recorded block sizes or launch geometry"],
            counter_test=for_cause("launch_geometry"),
        )

    calculation = (
        f"ceil({ctx.value('m')}/{ctx.value('block_m')}) x ceil({ctx.value('n')}/{ctx.value('block_n')})"
        f" = {programs} programs"
    )
    limitations = [
        "program count is derived arithmetic from the recorded shape and block sizes",
        "program count alone is not a measurement of achieved occupancy",
    ]
    if sm_count is None:
        return Assessment(
            cause_id="launch_geometry",
            title="Launch geometry",
            claim=(
                f"The grid launches {programs} programs, but the SM count was not recorded, "
                "so coverage of the device cannot be judged."
            ),
            subject_path=path,
            evidence=["grid_x", "grid_y", "grid_programs", "sm_count", "block_m", "block_n"],
            calculation=calculation,
            source="strategy evidence: geometry",
            limitations=limitations
            + ["without a measured SM count no launch-coverage conclusion is allowed (rules v1)"],
            missing_evidence=["the GPU multiprocessor count for this run"],
            counter_test=for_cause("launch_geometry"),
        )

    return Assessment(
        cause_id="launch_geometry",
        title="Launch geometry",
        claim=(
            f"The grid launches {programs} programs ({grid_x} x {grid_y}) on a device with "
            f"{sm_count} SMs."
        ),
        subject_path=path,
        evidence=["grid_x", "grid_y", "grid_programs", "sm_count", "block_m", "block_n"],
        calculation=f"{programs} / {sm_count} SMs = {programs / sm_count:.2f} programs per SM",
        source="strategy evidence: geometry and environment",
        limitations=limitations,
        attribution="not_isolated",
        counter_test=for_cause("launch_geometry"),
        allow_verified=True,
    )
