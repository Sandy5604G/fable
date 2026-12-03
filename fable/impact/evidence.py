"""Read the measurements an impact calculation is allowed to consume.

The only source is the experiment store. A result is built from the baseline
and candidate medians of one stored run, and the run must be usable: a
flagged baseline, a correctness failure or a strategy the run never measured
is refused with the reason, not silently replaced by another experiment.
"""

from __future__ import annotations

import math

from fable import store
from fable.impact.model import ImpactError
from fable.research.index import build_index, has_anomaly

PATHS = {"single_kernel": "fused_single", "block_pipeline": "block_pipeline"}
STRATEGY_NAMES = tuple(PATHS)


def _finite(value) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    number = float(value)
    return number if math.isfinite(number) else None


def _entry(experiment_id: int) -> dict:
    for entry in build_index(with_explanations=False):
        if entry["experiment_id"] == experiment_id:
            return entry
    raise ImpactError("experiment_id", f"no experiment {experiment_id} in the store")


def _evidence_row(row: dict, path: str | None) -> dict | None:
    for item in row.get("evidence") or []:
        if item.get("path") == path:
            return item
    return None


def facts(experiment_id: int, strategy: str | None = None) -> dict:
    """Measured latency facts for one experiment, or a refusal.

    ``strategy`` selects which recorded strategy is treated as the candidate.
    When omitted the strategy the run executed is used.
    """
    if strategy is not None and strategy not in STRATEGY_NAMES:
        raise ImpactError("strategy", f"must be one of {list(STRATEGY_NAMES)} or null")
    row = store.get_experiment(int(experiment_id))
    if row is None:
        raise ImpactError("experiment_id", f"no experiment {experiment_id} in the store")
    entry = _entry(int(experiment_id))
    if has_anomaly(entry):
        raise ImpactError(
            "experiment_id",
            f"experiment {experiment_id} carries the baseline_suspect flag; "
            "a flagged baseline cannot feed an impact calculation",
        )
    correctness = entry.get("correctness") or {}
    if correctness.get("status") == "fail":
        raise ImpactError(
            "experiment_id",
            f"experiment {experiment_id} failed its correctness comparison; a wrong "
            "kernel has no performance impact worth projecting",
        )

    result = row.get("result") or {}
    baseline = _finite(result.get("baseline_median_ms"))
    strategies = result.get("strategies") if isinstance(result.get("strategies"), dict) else {}
    executed = result.get("execution_strategy")
    chosen = strategy or executed
    if chosen not in STRATEGY_NAMES:
        raise ImpactError(
            "strategy",
            f"experiment {experiment_id} recorded no recognised execution strategy "
            f"({executed!r}); name single_kernel or block_pipeline explicitly",
        )
    candidate = _finite(strategies.get(chosen))
    if baseline is None:
        raise ImpactError(
            "experiment_id",
            f"experiment {experiment_id} stores no measured baseline; impact needs a "
            "measured comparison, not a placeholder",
        )
    if candidate is None or candidate <= 0:
        raise ImpactError(
            "strategy",
            f"{chosen} was not measured in experiment {experiment_id}",
        )

    path = PATHS[chosen]
    evidence = _evidence_row(row, path)
    steady = (evidence or {}).get("steady_state") or {}
    samples_n = steady.get("samples_n")
    if not isinstance(samples_n, int) or isinstance(samples_n, bool):
        samples_n = None
    environment = row.get("environment") or {}
    workload = row.get("workload") or {}
    limitations = []
    if correctness.get("status") != "pass":
        limitations.append("correctness was not recorded for this run; it is not proof of a correct kernel")
    if samples_n is None:
        limitations.append("no steady-state sample count was stored; stability is unverified")
    if not environment.get("hardware_fingerprint"):
        limitations.append("the run recorded no hardware fingerprint; results are attributable only to this installation")
    return {
        "experiment_id": int(experiment_id),
        "kernel": row.get("kernel"),
        "strategy": chosen,
        "path": path,
        "baseline_median_ms": baseline,
        "candidate_median_ms": candidate,
        "ratio": baseline / candidate,
        "samples_n": samples_n,
        "dispersion": {
            "p10_ms": _finite(steady.get("p10_ms")),
            "p90_ms": _finite(steady.get("p90_ms")),
            "stdev_ms": _finite(steady.get("stdev_ms")),
        },
        "first_call_ms": _finite(result.get("first_call_ms")) or _finite(result.get("compile_time_ms")),
        "correctness_status": correctness.get("status"),
        "dims": dict(entry.get("dims") or {}),
        "dtype": workload.get("dtype"),
        "hardware": dict(entry.get("hardware") or {}),
        "limitations": limitations,
        "source_measurements": {
            "baseline_median_ms": {
                "experiment_id": int(experiment_id),
                "field": "result.baseline_median_ms",
                "label": "measured",
            },
            "candidate_median_ms": {
                "experiment_id": int(experiment_id),
                "field": f"result.strategies.{chosen}",
                "label": "measured",
            },
            "ratio": {
                "experiment_id": int(experiment_id),
                "field": "result.baseline_median_ms / result.strategies",
                "label": "derived",
            },
            "samples_n": {
                "experiment_id": int(experiment_id),
                "field": f"evidence[{path}].steady_state.samples_n",
                "label": "measured" if samples_n is not None else "unavailable",
            },
        },
    }
