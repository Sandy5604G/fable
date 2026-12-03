"""Phase 6: translate stored kernel measurements into qualified impact.

The data map behind every calculation:

    impact input                 source (single source of truth)
    --------------------------   -------------------------------------------
    baseline median latency      result.baseline_median_ms (Phase 2 evidence)
    candidate median latency     result.strategies[<strategy>] (Phase 2)
    sample count / dispersion    evidence[<path>].steady_state (Phase 2)
    correctness                  evidence[<path>].correctness (Phase 2)
    first call / compilation     result.first_call_ms (Phase 2)
    baseline anomaly flag        quality_flags via the Phase 5 index
    hardware identity            environment fingerprint (Phase 2)
    kernel speedup for models    the ratio above (derived)

Nothing here benchmarks a kernel or writes to the store. A calculation that
needs an input FABLE never recorded (gpu utilisation, model latency, optimized
fraction, memory traffic) refuses with ``ImpactError`` or returns an
``unavailable`` section naming the missing input.
"""

from fable.impact.amdahl import analyze as amdahl_analysis, overall_speedup
from fable.impact.capacity import explore as capacity_exploration
from fable.impact.deployment import model_impact
from fable.impact.evidence import facts
from fable.impact.model import ImpactError
from fable.impact.report import build as build_report
from fable.impact.report import save, to_csv, to_json, to_markdown
from fable.impact.schema import EVIDENCE_CATEGORIES, MODEL_VERSIONS
from fable.impact.simulator import simulate
from fable.impact.tradeoff import analyze as tradeoff_analysis

__all__ = [
    "EVIDENCE_CATEGORIES",
    "MODEL_VERSIONS",
    "ImpactError",
    "amdahl_analysis",
    "build_report",
    "capacity_exploration",
    "facts",
    "model_impact",
    "overall_speedup",
    "save",
    "simulate",
    "to_csv",
    "to_json",
    "to_markdown",
    "tradeoff_analysis",
]
