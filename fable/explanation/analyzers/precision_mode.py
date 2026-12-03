"""precision_mode: which arithmetic mode did the compiled kernel use?

The requested dtype is recorded with the workload. The dtype the compiled
kernel actually executed and its dot-product precision settings are not, and
requesting float32 does not rule out reduced-precision dot products. In model
v1 no run records the executed precision, so this cause cannot be verified.
"""

from __future__ import annotations

from fable.explanation.analyzers.base import AnalysisContext, Assessment
from fable.explanation.counter_tests import for_cause


def assess(ctx: AnalysisContext, path: str) -> Assessment | None:
    missing = []
    if not ctx.present("execution_dtype"):
        missing.append("the dtype observed at run time (only the requested dtype is recorded)")
    if path != ctx.loaded.primary_path or not ctx.present("kernel_source_hash"):
        missing.append("the identity of the compiled variant for this path")
    missing.append("the compiler's dot-product precision setting")

    evidence = ["dtype", "execution_dtype"]
    if path == ctx.loaded.primary_path:
        evidence.append("kernel_source_hash")
    return Assessment(
        cause_id="precision_mode",
        title="Precision mode",
        claim="Which arithmetic mode did the compiled kernel use?",
        subject_path=path,
        evidence=evidence,
        source="experiment.workload and strategy evidence",
        limitations=[
            "the declared dtype is the requested dtype, not necessarily the executed one",
            "a compiled kernel may use reduced-precision dot products without changing the output dtype",
            "dtype alone does not identify the dot-product precision of the compiled variant",
        ],
        missing_evidence=missing,
        counter_test=for_cause("precision_mode"),
    )
