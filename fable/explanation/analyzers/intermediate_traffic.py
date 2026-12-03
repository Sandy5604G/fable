"""intermediate_traffic: how much tensor data does each path write and read?

The traffic model is analytical (``traffic_v1``): the fused path keeps the
hidden activation in registers, the block pipeline materialises it. The
estimate is not a profiled byte count, so the cause is inferred, never
verified.
"""

from __future__ import annotations

from fable.explanation.analyzers.base import AnalysisContext, Assessment
from fable.explanation.counter_tests import for_cause


def assess(ctx: AnalysisContext, path: str) -> Assessment | None:
    key = "intermediate_bytes_single" if path == "fused_single" else "intermediate_bytes_block"
    if key not in ctx.facts:
        return None
    if ctx.label(key) == "unavailable":
        return Assessment(
            cause_id="intermediate_traffic",
            title="Intermediate memory traffic",
            claim="How much intermediate traffic does this path produce?",
            subject_path=path,
            evidence=["m", "h", "dtype"],
            source="analysis.memory traffic_v1",
            limitations=["the intermediate is neither measured nor modelled for this path"],
            missing_evidence=["a measured or modelled intermediate traffic for this path"],
            counter_test=for_cause("intermediate_traffic"),
        )

    bytes_estimate = ctx.value(key)
    model = ctx.facts[key].model
    if path == "fused_single":
        claim = "The fused path writes no hidden activation to global memory."
        calculation = "0 bytes: the hidden activation stays in registers"
        limitations = [
            "analytical model, not a profiled byte count",
            "at this size the estimate is far below the memory budget and does not explain a gap by itself",
        ]
    else:
        claim = "The block pipeline materialises the hidden activation, then reads it back."
        calculation = f"2 * M * H * element size = {bytes_estimate} bytes written and read"
        limitations = ["analytical model, not a profiled byte count"]

    return Assessment(
        cause_id="intermediate_traffic",
        title="Intermediate memory traffic",
        claim=claim,
        subject_path=path,
        evidence=["m", "h", "dtype", key],
        calculation=calculation,
        source=f"analysis.memory {model}",
        limitations=limitations,
        attribution="not_isolated",
        counter_test=for_cause("intermediate_traffic"),
        inferred_from=key,
    )
