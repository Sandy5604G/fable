"""Evidence records for one measured strategy.

These builders collect what a run can actually observe. They do not decide
whether a strategy won, why it won, or which cause mattered; those questions
belong to the explanation layer.

Every record states what was measured, with what tool, and what was not
measured. Absent measurements are recorded as unavailable with a reason, never
as zero.
"""

from __future__ import annotations

import hashlib

import torch

from fable.kernels.triton_ops import kernel_source, last_compiled_metadata

EVIDENCE_SCHEMA = "fable.experiment.strategy_evidence/1"
TIMING_SCHEMA = "fable.experiment.timing/1"


def _cdiv(a: int, b: int) -> int:
    return -(-int(a) // int(b))


def _config_dict(config) -> dict | None:
    if config is None:
        return None
    if isinstance(config, dict):
        return dict(config)
    as_dict = getattr(config, "as_dict", None)
    if callable(as_dict):
        return as_dict()
    return None


def first_call_timing(ms: float | None, *, includes_compile: bool = True) -> dict:
    """The first call to an implementation, including any lazy compilation.

    FABLE measures the whole call. It does not separate compilation from the
    kernel execution that follows, so ``compile_only_ms`` is null rather than a
    number, and no launch overhead is inferred from these numbers.
    """
    if ms is None:
        return {
            "schema": TIMING_SCHEMA,
            "kind": "first_call",
            "available": False,
            "reason": "The first call was not timed for this strategy.",
        }
    includes = ["kernel_execution"]
    if includes_compile:
        includes.insert(0, "triton_compilation")
    return {
        "schema": TIMING_SCHEMA,
        "kind": "first_call",
        "available": True,
        "first_call_ms": ms,
        "includes": includes,
        "compile_only_ms": None,
        "compile_only_reason": (
            "Compilation is not separated from the first execution; no compile-only "
            "measurement exists for this run."
        ),
        "launch_overhead_ms": None,
        "launch_overhead_reason": "No launch-overhead measurement exists for this run.",
    }


def steady_state_timing(bench) -> dict:
    """Warm, repeated measurements with the raw samples kept."""
    stats = getattr(bench, "stats", {}) or {}
    notes = list(getattr(bench, "notes", []) or [])
    fell_back = any("fell back to wall-clock" in note for note in notes)
    on_cuda = str(getattr(bench, "device", "")).startswith("cuda")
    tool = "cuda_events" if on_cuda and torch.cuda.is_available() and not fell_back else "wall_clock"
    return {
        "schema": TIMING_SCHEMA,
        "kind": "steady_state",
        "available": bool(stats),
        "tool": tool,
        "device": getattr(bench, "device", None),
        "warmup": getattr(bench, "warmup", None),
        "reps": getattr(bench, "reps", None),
        "samples_n": stats.get("count"),
        "samples_ms": stats.get("samples_ms"),
        "median_ms": stats.get("median_ms"),
        "mean_ms": stats.get("mean_ms"),
        "p10_ms": stats.get("p10_ms"),
        "p90_ms": stats.get("p90_ms"),
        "p95_ms": stats.get("p95_ms"),
        "min_ms": stats.get("min_ms"),
        "max_ms": stats.get("max_ms"),
        "stdev_ms": stats.get("stdev_ms"),
        "cache_state": "unknown",
        "cache_state_reason": (
            "FABLE does not inspect Triton's compilation cache state. Every sample follows "
            "the recorded warm-up, so the steady-state figures describe a warm cache without "
            "asserting that a cache hit occurred."
        ),
        "notes": notes,
    }


def mlp_launch_geometry(dims: dict | None, config, sm_count: int | None) -> dict:
    """Derive the fused-MLP launch grid from the recorded shape and configuration.

    The grid lambda in ``run_fused_mlp`` is
    ``(cdiv(m, BLOCK_M), cdiv(n, BLOCK_N))`` over the flattened batch, so grid
    axis 0 tiles M and axis 1 tiles N.
    """
    cfg = _config_dict(config)
    if not dims or not cfg:
        return {
            "available": False,
            "reason": "The launch configuration was not recorded for this run, so the grid cannot be derived.",
        }
    try:
        m = int(dims["M"])
        n = int(dims["N"])
        block_m = int(cfg["BLOCK_M"])
        block_n = int(cfg["BLOCK_N"])
    except (KeyError, TypeError, ValueError) as exc:
        return {
            "available": False,
            "reason": f"Shape or configuration is incomplete ({type(exc).__name__}: {exc}).",
        }
    if block_m <= 0 or block_n <= 0:
        return {"available": False, "reason": f"Non-positive block size in configuration: {cfg}."}
    grid_x = _cdiv(m, block_m)
    grid_y = _cdiv(n, block_n)
    programs = grid_x * grid_y
    return {
        "available": True,
        "kernel": "fused_mlp",
        "grid": [grid_x, grid_y],
        "grid_x_tiles_batch": grid_x,
        "grid_y_tiles_n": grid_y,
        "programs": programs,
        "n_tiles": grid_y,
        "block_m": block_m,
        "block_n": block_n,
        "sm_count": sm_count,
        "programs_per_sm": (programs / sm_count) if sm_count else None,
        "programs_per_sm_reason": (
            None if sm_count else "The multiprocessor count was not recorded with this run."
        ),
        "derivation": f"ceil({m}/{block_m}) x ceil({n}/{block_n}) = {grid_x} x {grid_y}",
        "source": "derived from the grid lambda in run_fused_mlp and the recorded configuration",
    }


def kernel_snapshot(kernel_name: str) -> dict:
    """Source identity and whatever Triton exposes about the compiled variant.

    Triton reports the most recently compiled variant for a kernel name, not the
    variant for a particular configuration. The record says so rather than
    implying the metadata belongs to the configuration that was measured.
    """
    record = {
        "kernel": kernel_name,
        "capture_point": "immediately after this strategy's first execution",
        "source_sha256": None,
        "source_chars": None,
        "source_available": False,
        "metadata": None,
        "metadata_source": "triton_last_compiled_variant_for_kernel_name",
        "config_correspondence": "unverified",
        "config_correspondence_reason": (
            "Triton reports the last compiled variant per kernel name; FABLE cannot match it to "
            "the specific configuration without a keyed cache inspection."
        ),
    }
    problems: list[str] = []
    try:
        source = kernel_source(kernel_name)
        record["source_sha256"] = hashlib.sha256(source.encode("utf-8")).hexdigest()
        record["source_chars"] = len(source)
        record["source_available"] = True
    except Exception as exc:  # backend unavailable, or an unknown kernel name
        problems.append(f"kernel source unavailable ({type(exc).__name__}: {exc})")
    try:
        metadata = last_compiled_metadata(kernel_name)
    except Exception as exc:
        metadata = None
        problems.append(f"compiled metadata unavailable ({type(exc).__name__}: {exc})")
    if metadata:
        record["metadata"] = metadata
    else:
        problems.append(
            "Triton exposed no compiled metadata for this kernel (no compilation occurred or the backend is unavailable)"
        )
    if problems:
        record["reason"] = "; ".join(problems)
    return record


def strategy_evidence(
    *,
    strategy: str,
    path: str,
    device: str,
    config,
    first_call: dict | None,
    bench,
    correctness: dict | None,
    kernels: list[dict],
    geometry: dict,
    notes: list[str] | None = None,
) -> dict:
    return {
        "schema": EVIDENCE_SCHEMA,
        "strategy": strategy,
        "path": path,
        "device": device,
        "config": _config_dict(config),
        "first_call": first_call,
        "steady_state": steady_state_timing(bench) if bench is not None else None,
        "correctness": correctness,
        "kernels": list(kernels or []),
        "geometry": geometry,
        "notes": list(notes or []),
    }
