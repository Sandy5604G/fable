"""projection_recomputation: does the fused kernel redo work per output tile?

The fused kernel keeps the hidden activation in registers and recomputes both
input projections for each output tile. The tile count follows from N and
BLOCK_N; the source hash identifies which implementation produced the output.
Neither proves that the recomputation dominates the measured time, so the
cause stays suspected in model v1.
"""

from __future__ import annotations

from fable.explanation.analyzers.base import AnalysisContext, Assessment
from fable.explanation.counter_tests import for_cause


def assess(ctx: AnalysisContext, path: str) -> Assessment | None:
    if path != "fused_single":
        # The block pipeline materialises the hidden projection once; there is
        # no per-tile recomputation to explain.
        return None

    n = ctx.value("n")
    block_n = ctx.value("block_n")
    n_tiles = ctx.value("n_tiles")
    source_hash = ctx.value("kernel_source_hash")

    if n is None or block_n is None or n_tiles is None:
        return Assessment(
            cause_id="projection_recomputation",
            title="Projection recomputation",
            claim="Does the fused kernel repeat the first projection for each output tile?",
            subject_path=path,
            evidence=["kernel_source_hash", "n_tiles", "block_n", "n"],
            source="kernel identity and recorded configuration",
            limitations=["the tile count could not be derived, so the question cannot be asked"],
            missing_evidence=["BLOCK_N and N, or the recorded launch geometry"],
            counter_test=for_cause("projection_recomputation"),
        )

    if n_tiles <= 1:
        # One output tile means there is nothing to recompute.
        return None

    missing = []
    if source_hash is None:
        missing.append("the kernel source identity captured with the run")
    missing.append("an observation that the compiled kernel recomputes the projection per tile")

    return Assessment(
        cause_id="projection_recomputation",
        title="Projection recomputation",
        claim=(
            f"The output is covered by {n_tiles} tiles (ceil({n}/{block_n})), and the fused "
            "kernel holds the hidden activation in registers rather than in memory."
        ),
        subject_path=path,
        evidence=["kernel_source_hash", "n_tiles", "block_n", "n"],
        calculation=f"ceil({n}/{block_n}) = {n_tiles} output tiles, each of which needs the full hidden width",
        source=(
            "recorded kernel name and configuration; the per-tile recomputation itself was not observed"
            if source_hash is None
            else "kernel source hash and configuration; the per-tile recomputation itself was not observed"
        ),
        limitations=[
            "the tile count does not by itself prove repeated computation",
            "no measurement isolates recomputation from other costs",
        ],
        hypothesis=(
            f"each of the {n_tiles} output-tile programs recomputes both input projections for the "
            "full hidden width, so the fused kernel does up to "
            f"{n_tiles}x the first-projection work of a materialised design"
        ),
        missing_evidence=missing,
        counter_test=for_cause("projection_recomputation"),
        suspected_when=True,
    )
