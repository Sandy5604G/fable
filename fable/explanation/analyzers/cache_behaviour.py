"""cache_behaviour: could cache behaviour explain the difference?

Cache claims require counters. FABLE records no L2 or DRAM measurements, so an
unknown cache state stays unknown.
"""

from __future__ import annotations

from fable.explanation.analyzers.base import AnalysisContext, Assessment
from fable.explanation.counter_tests import for_cause


def assess(ctx: AnalysisContext, path: str) -> Assessment | None:
    if ctx.present("l2_hit_rate", "dram_throughput_pct"):
        return Assessment(
            cause_id="cache_behaviour",
            title="Cache and data movement",
            claim="The profiler recorded cache behaviour for this path.",
            subject_path=path,
            evidence=["l2_hit_rate", "dram_throughput_pct"],
            calculation=(
                f"l2_hit_rate={ctx.value('l2_hit_rate')}, "
                f"dram_throughput_pct={ctx.value('dram_throughput_pct')}"
            ),
            source="profiler",
            limitations=["counters describe traffic, not its share of the latency gap"],
            attribution="not_isolated",
            counter_test=for_cause("cache_behaviour"),
            allow_verified=True,
        )
    return Assessment(
        cause_id="cache_behaviour",
        title="Cache and data movement",
        claim="Could cache behaviour explain part of the difference?",
        subject_path=path,
        evidence=[],
        source="profiler",
        limitations=["FABLE records no cache or memory-throughput counters"],
        missing_evidence=["L2 hit rate and DRAM throughput from a hardware profiler"],
        counter_test=for_cause("cache_behaviour"),
    )
