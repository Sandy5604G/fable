"""Load one stored experiment into a normalized, read-only evidence view.

Phase 3 starts here. The loader reads what Phase 2 persisted and nothing else:
the experiment row, its per-strategy ``experiment_evidence`` rows, the
environment snapshot recorded with the run, and its quality flags.

Two generations of records exist:

``live``
    Phase 2 persisted per-strategy evidence (samples, first-call timing,
    kernel identity, launch geometry). Loaded from those rows.
``historical``
    Runs stored before Phase 2 carry only aggregate medians. Loaded from the
    ``result`` block, with every unrecorded quantity left absent. Nothing is
    back-filled from the current machine.

The loader never writes and never re-measures. The same stored rows produce
the same view every time.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from fable import store
from fable.benchmark.evidence import EVIDENCE_SCHEMA
from fable.explanation.validate import ExplanationError

SUPPORTED_KINDS = ("optimize",)
PATH_ORDER = ("pytorch_eager", "fused_single", "block_pipeline")
STORE_STRATEGY_PATH = {"single_kernel": "fused_single", "block_pipeline": "block_pipeline"}
PATH_LABEL = {
    "pytorch_eager": "PyTorch eager",
    "fused_single": "fused single kernel",
    "block_pipeline": "block pipeline",
}


def _finite(value) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    number = float(value)
    return number if math.isfinite(number) else None


def _int(value) -> int | None:
    if isinstance(value, bool) or not isinstance(value, int):
        return None
    return value


@dataclass(frozen=True)
class PathEvidence:
    """One execution path as it was recorded for this experiment."""

    path: str
    strategy: str | None
    available: bool
    first_call_ms: float | None
    first_call: dict | None
    steady: dict
    correctness: dict | None
    kernels: tuple[dict, ...]
    geometry: dict
    config: dict | None
    device: str | None
    unavailability_reason: str | None = None


@dataclass(frozen=True)
class LoadedExperiment:
    experiment_id: int
    kind: str
    kernel: str
    created_at: str
    workload: dict
    config: dict
    result: dict
    correctness: dict
    environment: dict
    quality_flags: tuple[dict, ...]
    evidence: tuple[dict, ...]
    generation_mode: str
    paths: dict[str, PathEvidence]
    primary_path: str

    @property
    def dims(self) -> dict:
        return self.workload.get("dims") or {}


def _steady(*, median, p10=None, p90=None, n=None, tool=None, cache_state=None) -> dict:
    return {
        "median_ms": median,
        "p10_ms": p10,
        "p90_ms": p90,
        "n": n,
        "tool": tool,
        "cache_state": cache_state,
    }


def _path_from_evidence(item: dict) -> PathEvidence:
    steady_raw = item.get("steady_state") or {}
    median = _finite(steady_raw.get("median_ms"))
    steady = _steady(
        median=median,
        p10=_finite(steady_raw.get("p10_ms")),
        p90=_finite(steady_raw.get("p90_ms")),
        n=_int(steady_raw.get("samples_n")),
        tool=steady_raw.get("tool"),
        cache_state=steady_raw.get("cache_state"),
    )
    first_call = item.get("first_call") if isinstance(item.get("first_call"), dict) else None
    first_call_ms = _finite((first_call or {}).get("first_call_ms"))
    geometry = item.get("geometry") if isinstance(item.get("geometry"), dict) else {}
    kernels = tuple(k for k in (item.get("kernels") or []) if isinstance(k, dict))
    return PathEvidence(
        path=item["path"],
        strategy=item.get("strategy"),
        available=median is not None,
        first_call_ms=first_call_ms,
        first_call=first_call,
        steady=steady,
        correctness=item.get("correctness") if isinstance(item.get("correctness"), dict) else None,
        kernels=kernels,
        geometry=geometry,
        config=item.get("config") if isinstance(item.get("config"), dict) else None,
        device=item.get("device"),
        unavailability_reason=(
            None if median is not None else "The strategy was recorded but no steady-state median exists."
        ),
    )


def _historical_paths(row: dict, kernel: str) -> dict[str, PathEvidence]:
    result = row.get("result") or {}
    strategies = result.get("strategies") or {}
    correctness = row.get("correctness") or {}
    executed = STORE_STRATEGY_PATH.get(result.get("execution_strategy") or "")

    baseline_ms = _finite(result.get("baseline_median_ms"))
    single_ms = _finite(strategies.get("single_kernel"))
    block_ms = _finite(strategies.get("block_pipeline"))
    first_call_ms = _finite(result.get("first_call_ms"))
    if first_call_ms is None:
        # Phase 2 renamed compile_time_ms to an explicit first-call alias.
        first_call_ms = _finite(result.get("compile_time_ms"))
    block_first_call_ms = _finite(result.get("block_first_call_ms"))
    # The stored first call belongs to the strategy that was executed; giving it
    # to any other path would misattribute the measurement.
    first_call_target = executed or "fused_single"
    single_first_call = first_call_ms if first_call_target == "fused_single" else None
    if first_call_target == "block_pipeline" and block_first_call_ms is None:
        block_first_call_ms = first_call_ms

    def recorded_correctness(path: str) -> dict | None:
        # The stored correctness belongs to the strategy that produced the
        # output; attaching it to an untested strategy would be a fabrication.
        if executed == path and correctness.get("allclose") is not None:
            return dict(correctness)
        return None

    paths: dict[str, PathEvidence] = {}
    paths["pytorch_eager"] = PathEvidence(
        path="pytorch_eager",
        strategy="baseline",
        available=baseline_ms is not None,
        first_call_ms=None,
        first_call=None,
        steady=_steady(median=baseline_ms),
        correctness=None,
        kernels=(),
        geometry={
            "available": False,
            "reason": "PyTorch eager execution has no FABLE launch configuration.",
        },
        config=None,
        device=(result.get("device") or (row.get("environment") or {}).get("device")),
        unavailability_reason=None if baseline_ms is not None else "The baseline median was not stored.",
    )
    paths["fused_single"] = PathEvidence(
        path="fused_single",
        strategy="single_kernel",
        available=single_ms is not None,
        first_call_ms=single_first_call,
        first_call=None,
        steady=_steady(median=single_ms),
        correctness=recorded_correctness("fused_single"),
        kernels=(),
        geometry={"available": False, "reason": "Launch geometry was not persisted with this run."},
        config=None,
        device=None,
        unavailability_reason=None if single_ms is not None else "The single-kernel median was not stored.",
    )
    if kernel == "fused_mlp":
        paths["block_pipeline"] = PathEvidence(
            path="block_pipeline",
            strategy="block_pipeline",
            available=block_ms is not None,
            first_call_ms=block_first_call_ms,
            first_call=None,
            steady=_steady(median=block_ms),
            correctness=recorded_correctness("block_pipeline"),
            kernels=(),
            geometry={"available": False, "reason": "Launch geometry was not persisted with this run."},
            config=None,
            device=None,
            unavailability_reason=None if block_ms is not None else "The block-pipeline median was not stored.",
        )
    return paths


def _primary_path(row: dict, paths: dict[str, PathEvidence]) -> str:
    result = row.get("result") or {}
    executed = STORE_STRATEGY_PATH.get(result.get("execution_strategy") or "")
    if executed and executed in paths and paths[executed].available:
        return executed
    for path in ("fused_single", "block_pipeline"):
        if path in paths and paths[path].available:
            return path
    return "fused_single"


def load_experiment(experiment_id: int) -> LoadedExperiment:
    """Read one stored experiment. Raises ``ExplanationError`` on bad input."""
    row = store.get_experiment(int(experiment_id))
    if row is None:
        raise ExplanationError("experiment_id", f"no experiment {experiment_id} in the store")
    kind = row.get("kind")
    if kind not in SUPPORTED_KINDS:
        raise ExplanationError(
            "kind",
            f"explanation records are defined for optimization experiments, not {kind!r}",
        )
    kernel = row.get("kernel") or "unknown"
    workload = row.get("workload") or {}
    dims = workload.get("dims") or {}
    for axis in ("M", "K", "H", "N"):
        value = dims.get(axis)
        if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
            raise ExplanationError("workload.dims", f"{axis} must be a recorded positive integer")

    evidence_rows = tuple(item for item in (row.get("evidence") or []) if isinstance(item, dict))
    live_rows = [item for item in evidence_rows if item.get("schema") == EVIDENCE_SCHEMA]
    live_rows.sort(key=lambda item: PATH_ORDER.index(item["path"]) if item.get("path") in PATH_ORDER else 99)

    if live_rows:
        generation_mode = "live"
        paths = {item["path"]: _path_from_evidence(item) for item in live_rows if item.get("path")}
    else:
        generation_mode = "historical"
        paths = _historical_paths(row, kernel)
    if not paths:
        raise ExplanationError("evidence", "the record has no usable strategy evidence")

    primary = _primary_path(row, paths)
    if kernel != "fused_mlp":
        paths.pop("block_pipeline", None)

    return LoadedExperiment(
        experiment_id=int(row["id"]),
        kind=kind,
        kernel=kernel,
        created_at=row["created_at"],
        workload=workload,
        config=row.get("config") or {},
        result=row.get("result") or {},
        correctness=row.get("correctness") or {},
        environment=row.get("environment") or {},
        quality_flags=tuple(f for f in (row.get("quality_flags") or []) if isinstance(f, dict)),
        evidence=evidence_rows,
        generation_mode=generation_mode,
        paths=paths,
        primary_path=primary,
    )


def baseline_anomalous(loaded: LoadedExperiment) -> bool:
    return any(flag.get("code") == "baseline_suspect" for flag in loaded.quality_flags)


def correctness_ok(loaded: LoadedExperiment) -> bool | None:
    """Correctness of the path whose timing the record reports."""
    path = loaded.paths.get(loaded.primary_path)
    if path is None or path.correctness is None:
        allclose = loaded.correctness.get("allclose")
        return bool(allclose) if isinstance(allclose, bool) else None
    allclose = path.correctness.get("allclose")
    return bool(allclose) if isinstance(allclose, bool) else None
