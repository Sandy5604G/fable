"""Historical explanation builder.

Builds ``fable.explanation/1`` records from stored experiments using only the
facts that were recorded with the run. Nothing is back-filled from the current
machine: a missing fact becomes ``unavailable`` and the cause that needs it is
``unknown`` or ``suspected``.
"""

from __future__ import annotations

from datetime import datetime, timezone
from uuid import uuid4

from fable import store
from fable.explanation.models import Cause, ExplanationRecord, Fact
from fable.explanation.schema import MODEL_VERSION, PARITY_MEDIAN_BAND, rules_hash
from fable.explanation.validate import ExplanationError

DTYPE_BYTES = {"float32": 4, "float16": 2, "bfloat16": 2}
PATH_LABEL = {
    "pytorch_eager": "PyTorch eager",
    "fused_single": "fused single kernel",
    "block_pipeline": "block pipeline",
}
STORE_STRATEGY_PATH = {"single_kernel": "fused_single", "block_pipeline": "block_pipeline"}


def _cdiv(a: int, b: int) -> int:
    return -(-a // b)


def _num(value) -> float | None:
    return float(value) if isinstance(value, (int, float)) else None


def _class_for(ratio: float | None) -> str:
    if ratio is None:
        return "inconclusive"
    if ratio > 1.0 + PARITY_MEDIAN_BAND:
        return "candidate_faster"
    if ratio < 1.0 - PARITY_MEDIAN_BAND:
        return "candidate_slower"
    return "parity"


def _unknown(
    cause_id: str,
    path: str,
    title: str,
    claim: str,
    *,
    evidence: list[str],
    missing: list[str],
    limitations: list[str],
    calculation: str | None = None,
) -> Cause:
    return Cause(
        cause_id=cause_id,
        title=title,
        claim=claim,
        status="unknown",
        subject_path=path,
        evidence=evidence,
        calculation=calculation,
        source="stored experiment record",
        limitations=limitations,
        missing_evidence=missing,
    )


def build_historical_explanation(experiment_id: int) -> dict:
    """Return a validated-shape record for a stored experiment, or raise."""
    row = store.get_experiment(int(experiment_id))
    if row is None:
        raise ExplanationError("experiment_id", f"no experiment {experiment_id} in the store")

    workload = row.get("workload") or {}
    dims = workload.get("dims") or {}
    config = row.get("config") or {}
    result = row.get("result") or {}
    correctness = row.get("correctness") or {}
    environment = row.get("environment") or {}

    m, k = dims.get("M"), dims.get("K")
    h, n = dims.get("H"), dims.get("N")
    if not all(isinstance(v, int) and v > 0 for v in (m, k, h, n)):
        raise ExplanationError("workload.dims", "M, K, H and N must be recorded integers")

    dtype = workload.get("dtype") or "float32"
    activation = workload.get("activation")
    gated = workload.get("gated")

    block_m = config.get("BLOCK_M")
    block_n = config.get("BLOCK_N")
    block_h = config.get("BLOCK_H")
    block_k = config.get("BLOCK_K")
    num_warps = config.get("num_warps")
    num_stages = config.get("num_stages")

    facts: list[Fact] = []

    def add(key, value, label, unit=None, source=None, method=None, ref=None,
            inputs=None, model=None, reason=None):
        facts.append(Fact(
            key=key, value=value, label=label, unit=unit, source=source, method=method,
            evidence_ref=ref, inputs=inputs, model=model, reason=reason,
        ))

    # Workload and configuration (recorded with the run).
    add("m", m, "measured", "rows", "experiment.workload", "declared workload", "/workload/dims/M")
    add("k", k, "measured", "cols", "experiment.workload", "declared workload", "/workload/dims/K")
    add("h", h, "measured", "cols", "experiment.workload", "declared workload", "/workload/dims/H")
    add("n", n, "measured", "cols", "experiment.workload", "declared workload", "/workload/dims/N")
    add("dtype", dtype, "measured", None, "experiment.workload", "declared dtype", "/workload/dtype")
    if activation is not None:
        add("activation", activation, "measured", None, "experiment.workload", "declared activation", "/workload/activation")
    for key, value in (("block_m", block_m), ("block_n", block_n), ("block_h", block_h),
                       ("block_k", block_k), ("num_warps", num_warps), ("num_stages", num_stages)):
        if isinstance(value, int):
            add(key, value, "measured", None, "experiment.config",
                "tuning configuration", f"/config/{key.upper()}")
        else:
            add(key, None, "unavailable", source="experiment.config",
                reason=f"{key.upper()} was not recorded for this run")

    # Launch geometry: arithmetic from recorded values, no hardware assumption.
    if all(isinstance(v, int) for v in (block_m, block_n)):
        grid_x = _cdiv(m, block_m)
        grid_y = _cdiv(n, block_n)
        add("grid_x", grid_x, "derived", "programs", "triton_ops grid",
            f"ceil(M / BLOCK_M) = ceil({m} / {block_m})", inputs=["m", "block_m"])
        add("grid_y", grid_y, "derived", "programs", "triton_ops grid",
            f"ceil(N / BLOCK_N) = ceil({n} / {block_n})", inputs=["n", "block_n"])
        add("grid_programs", grid_x * grid_y, "derived", "programs", "triton_ops grid",
            "grid_x * grid_y", inputs=["grid_x", "grid_y"])
        add("n_tiles", grid_y, "derived", "tiles", "triton_ops grid",
            "ceil(N / BLOCK_N)", inputs=["n", "block_n"])
    else:
        for key in ("grid_x", "grid_y", "grid_programs", "n_tiles"):
            add(key, None, "unavailable", reason="BLOCK_M / BLOCK_N were not recorded")

    # Hardware context.
    if environment.get("gpu_name"):
        add("gpu_name", environment["gpu_name"], "measured", None, "environment", "probe snapshot", "/environment/gpu_name")
    if environment.get("compute_capability"):
        add("compute_capability", environment["compute_capability"], "measured", None, "environment", "probe snapshot", "/environment/compute_capability")
    if environment.get("driver_version"):
        add("driver_version", environment["driver_version"], "measured", None, "environment", "probe snapshot", "/environment/driver_version")
    add("sm_count", None, "unavailable", "SMs", "environment",
        reason="the benchmark environment snapshot does not record multiprocessor_count")
    add("hardware_fingerprint", None, "unavailable", source="environment",
        reason="no hardware fingerprint was stored with this run")

    # Timing. first_call_ms is the first forward call *including* compilation.
    baseline_ms = _num(result.get("baseline_median_ms"))
    strategies = result.get("strategies") or {}
    single_ms = _num(strategies.get("single_kernel"))
    block_ms = _num(strategies.get("block_pipeline"))
    first_call_ms = _num(result.get("compile_time_ms"))

    if baseline_ms is not None:
        add("baseline_median_ms", baseline_ms, "measured", "ms", "benchmark harness",
            "median of steady-state samples", "/result/baseline_median_ms")
    if single_ms is not None:
        add("fused_single_median_ms", single_ms, "measured", "ms", "benchmark harness",
            "median of steady-state samples", "/result/strategies/single_kernel")
    if block_ms is not None:
        add("block_median_ms", block_ms, "measured", "ms", "benchmark harness",
            "median of steady-state samples", "/result/strategies/block_pipeline")
    if first_call_ms is not None:
        add("first_call_ms", first_call_ms, "measured", "ms", "engine._time_first_call",
            "first forward call, including Triton compilation", "/result/compile_time_ms")
    add("compile_cache_hit", None, "unavailable", source="engine",
        reason="cache state at compile time was not recorded")
    add("launch_overhead_ms", None, "unavailable", "ms", "benchmark harness",
        reason="no dedicated launch measurement exists")
    add("baseline_p10_ms", None, "unavailable", "ms", "store",
        reason="per-iteration samples were not persisted")

    # Correctness and provenance.
    if correctness.get("allclose") is not None:
        add("allclose", bool(correctness["allclose"]), "measured", None, "correctness gate",
            "tolerance comparison against the PyTorch reference", "/correctness/allclose")
    if correctness.get("max_abs_error") is not None:
        add("max_abs_error", float(correctness["max_abs_error"]), "measured", None, "correctness gate",
            "max |reference - candidate|", "/correctness/max_abs_error")
    add("kernel_source_hash", None, "unavailable", source="kernels/triton_ops.kernel_source",
        reason="kernel source was not hashed when the run was stored")
    for key in ("n_regs", "n_spills", "shared_memory_bytes"):
        add(key, None, "unavailable", source="last_compiled_metadata",
            reason="compiler metadata is computed at run time and discarded by _persist")
    add("achieved_occupancy_pct", None, "unavailable", "%", "profiler",
        reason="no profiler measurement exists")
    add("l2_hit_rate", None, "unavailable", None, "profiler", reason="no profiler measurement exists")
    add("dram_throughput_pct", None, "unavailable", "%", "profiler", reason="no profiler measurement exists")

    # Traffic model v1 (estimated, never measured).
    bytes_per_element = DTYPE_BYTES.get(dtype, 4)
    block_traffic = 2 * m * h * bytes_per_element if block_ms is not None else None
    add("intermediate_bytes_single", 0, "estimated", "bytes", "analysis.memory",
        f"hidden is never written to global memory (dtype {dtype})", model="traffic_v1")
    add("intermediate_bytes_block", block_traffic,
        "estimated" if block_traffic is not None else "unavailable", "bytes", "analysis.memory",
        f"2 * M * H * {bytes_per_element} = {block_traffic}" if block_traffic else None,
        model="traffic_v1" if block_traffic is not None else None,
        reason=None if block_traffic is not None else "block pipeline was not measured")

    # Strategy rows.
    rows = []
    rows.append({
        "path": "pytorch_eager",
        "available": baseline_ms is not None,
        "first_call_ms": None,
        "compile_cache_hit": None,
        "steady": {"median_ms": baseline_ms, "p10_ms": None, "p90_ms": None, "n": None},
        "correctness": None,
        "unavailability_reason": None if baseline_ms is not None else "baseline was not stored",
    })
    rows.append({
        "path": "fused_single",
        "available": single_ms is not None,
        "first_call_ms": first_call_ms,
        "compile_cache_hit": "unknown" if first_call_ms is not None else None,
        "steady": {"median_ms": single_ms, "p10_ms": None, "p90_ms": None, "n": None},
        "correctness": {
            "allclose": correctness.get("allclose"),
            "max_abs_error": correctness.get("max_abs_error"),
        } if correctness.get("allclose") is not None else None,
        "unavailability_reason": None if single_ms is not None else "single kernel was not measured",
    })
    if row.get("kernel") == "fused_mlp":
        rows.append({
            "path": "block_pipeline",
            "available": block_ms is not None,
            "first_call_ms": None,
            "compile_cache_hit": None,
            "steady": {"median_ms": block_ms, "p10_ms": None, "p90_ms": None, "n": None},
            "correctness": None,
            "unavailability_reason": (
                None if block_ms is not None else "block pipeline was not measured"
            ),
        })

    # Comparisons against the PyTorch baseline.
    comparisons = []
    for path, median in (("fused_single", single_ms), ("block_pipeline", block_ms)):
        if median is None or baseline_ms is None:
            continue
        ratio = baseline_ms / median
        comparisons.append({
            "baseline_path": "pytorch_eager",
            "candidate_path": path,
            "baseline_median_ms": baseline_ms,
            "candidate_median_ms": median,
            "ratio": ratio,
            "ratio_p10_p90": None,
            "ratio_source": "steady_only",
            "dispersion": "insufficient_samples",
            "class": _class_for(ratio),
            "correctness": correctness.get("allclose") if path == "fused_single" else None,
        })

    # Causes.
    causes: list[Cause] = []
    grid_programs = next((f.value for f in facts if f.key == "grid_programs" and f.value is not None), None)
    if single_ms is not None:
        causes.append(_unknown(
            "launch_geometry", "fused_single", "Launch geometry",
            "Does the single kernel launch enough programs to fill the device?",
            evidence=["grid_x", "grid_y", "grid_programs", "block_m", "block_n", "sm_count"],
            missing=["sm_count"],
            limitations=[
                "program count is derived from the recorded block sizes and workload",
                "program count alone is not a measurement of achieved occupancy",
            ],
            calculation=(
                f"ceil({m}/{block_m}) x ceil({n}/{block_n}) = {grid_programs} programs"
                if grid_programs is not None else None
            ),
        ))
        causes.append(Cause(
            cause_id="projection_recomputation",
            title="Projection recomputation",
            claim="Does the fused kernel repeat the first projection for each output tile?",
            status="suspected",
            subject_path="fused_single",
            evidence=["n_tiles", "block_n", "n"],
            calculation=f"ceil({n}/{block_n}) = {_cdiv(n, block_n)} output tiles" if isinstance(block_n, int) else None,
            source="kernel name and configuration; kernel source was not hashed",
            limitations=["the tile count does not by itself prove repeated computation"],
            hypothesis=(
                "the fused kernel keeps the hidden activation in registers, so each of the "
                f"{_cdiv(n, block_n) if isinstance(block_n, int) else 'N'} output-tile programs "
                "recomputes both input projections for the full hidden width"
            ),
            missing_evidence=["kernel_source_hash"],
            counter_test={
                "kind": "block_n_sweep",
                "description": "re-run with BLOCK_N >= N so a single output tile exists, then compare steady-state latency",
                "status": "not_run",
                "evidence_ref": None,
            },
        ))
        causes.append(Cause(
            cause_id="intermediate_traffic",
            title="Intermediate memory traffic",
            claim="How much intermediate traffic does the fused path produce?",
            status="inferred",
            subject_path="fused_single",
            evidence=["m", "h", "dtype", "intermediate_bytes_single"],
            calculation="0 bytes: the hidden activation stays in registers and is never written",
            source="analysis.memory traffic_v1",
            limitations=[
                "analytical model, not a profiled byte count",
                "at this size the estimate is far below the memory budget and does not explain the gap",
            ],
            attribution="not_isolated",
        ))
        causes.append(_unknown(
            "resource_pressure", "fused_single", "Resource pressure",
            "What registers, spills and shared memory did the compiled kernel require?",
            evidence=["num_warps"],
            missing=["n_regs", "n_spills", "shared_memory_bytes"],
            limitations=["resource requirements would not establish achieved occupancy even if recorded"],
        ))
        causes.append(_unknown(
            "achieved_occupancy", "fused_single", "Achieved occupancy",
            "How much of the device was actually occupied during execution?",
            evidence=[],
            missing=["occupancy counters from a profiler"],
            limitations=["register and shared-memory counts cannot substitute for a measured occupancy"],
        ))
        causes.append(_unknown(
            "launch_overhead", "fused_single", "Launch overhead",
            "How much of the measured time is kernel-launch overhead?",
            evidence=["first_call_ms"],
            missing=["launch_overhead_ms"],
            limitations=["first_call_ms includes compilation and cannot be decomposed into launch cost"],
        ))
        causes.append(_unknown(
            "precision_mode", "fused_single", "Precision mode",
            "Which arithmetic mode did the compiled kernel use?",
            evidence=["dtype"],
            missing=["kernel_source_hash"],
            limitations=["dtype alone does not identify the dot-product precision of the compiled variant"],
        ))
        causes.append(_unknown(
            "cache_behaviour", "fused_single", "Cache and data movement",
            "Could cache behaviour explain part of the difference?",
            evidence=[],
            missing=["l2_hit_rate", "dram_throughput_pct"],
            limitations=["cache claims require profiler counters"],
        ))

    omitted = []
    if block_ms is not None:
        causes.append(_unknown(
            "launch_geometry", "block_pipeline", "Launch geometry",
            "Do the block-pipeline launches provide enough parallel work?",
            evidence=[],
            missing=["per-kernel grid of the two matmul launches"],
            limitations=["the block pipeline issues several kernels whose grids were not recorded"],
        ))
        causes.append(Cause(
            cause_id="intermediate_traffic",
            title="Intermediate memory traffic",
            claim="How much intermediate traffic does the block pipeline produce?",
            status="inferred",
            subject_path="block_pipeline",
            evidence=["m", "h", "dtype", "intermediate_bytes_block"],
            calculation=f"2 * {m} * {h} * {bytes_per_element} = {block_traffic} bytes written and read",
            source="analysis.memory traffic_v1",
            limitations=["analytical model, not a profiled byte count"],
            attribution="not_isolated",
        ))
        causes.append(_unknown(
            "resource_pressure", "block_pipeline", "Resource pressure",
            "What did the block-pipeline kernels require?",
            evidence=[],
            missing=["n_regs", "n_spills", "shared_memory_bytes"],
            limitations=["block-pipeline compiler metadata was not captured"],
        ))
        causes.append(_unknown(
            "achieved_occupancy", "block_pipeline", "Achieved occupancy",
            "How much of the device was occupied during the block pipeline?",
            evidence=[],
            missing=["occupancy counters from a profiler"],
            limitations=["no profiler measurement exists"],
        ))
        causes.append(_unknown(
            "launch_overhead", "block_pipeline", "Launch overhead",
            "What is the launch overhead of the multi-kernel pipeline?",
            evidence=[],
            missing=["launch_overhead_ms", "block first-call time"],
            limitations=["the block pipeline was timed only at steady state"],
        ))
        causes.append(_unknown(
            "precision_mode", "block_pipeline", "Precision mode",
            "Which arithmetic mode did the block-pipeline kernels use?",
            evidence=["dtype"],
            missing=["kernel_source_hash"],
            limitations=["dtype alone does not identify the compiled precision"],
        ))
        causes.append(_unknown(
            "cache_behaviour", "block_pipeline", "Cache and data movement",
            "Could cache behaviour explain the block-pipeline result?",
            evidence=[],
            missing=["l2_hit_rate", "dram_throughput_pct"],
            limitations=["cache claims require profiler counters"],
        ))
        omitted.append({
            "cause_id": "projection_recomputation",
            "subject_path": "block_pipeline",
            "reason": "not_applicable",
        })

    # Verdict: the recorded execution strategy leads; every measured path is named.
    primary = STORE_STRATEGY_PATH.get(result.get("execution_strategy") or "")
    if primary is None and comparisons:
        primary = comparisons[0]["candidate_path"]
    primary_comp = next((c for c in comparisons if c["candidate_path"] == primary), None)
    pieces = [
        f"{PATH_LABEL[c['candidate_path']]} {c['ratio']:.2f}x"
        for c in comparisons
    ]
    measured = "; ".join(pieces)
    absent = ["SM count", "kernel source hash", "compiler resource metadata"]
    text = (
        (f"Measured against PyTorch on this run: {measured}. " if measured else
         "No candidate path was measured against PyTorch on this run. ")
        + "No cause is verified for this record: "
        + ", ".join(absent)
        + " were not recorded with the run."
    )
    verdict = {
        "class": primary_comp["class"] if primary_comp else "inconclusive",
        "text": text,
        "references": [],
        "primary_candidate": primary,
        "parity_rule": "median_band_0.02_without_samples",
    }

    flags = [
        "historical_record",
        "sm_count_not_recorded",
        "compiler_metadata_not_persisted",
        "samples_not_persisted",
        "kernel_source_not_hashed",
    ]
    if block_ms is not None and correctness.get("allclose") is None:
        flags.append("block_correctness_not_persisted")

    record = ExplanationRecord(
        explanation_id=str(uuid4()),
        run_uid=str(uuid4()),
        experiment_id=row["id"],
        kernel=row.get("kernel") or "unknown",
        run_started_at=row["created_at"],
        generated_at=datetime.now(timezone.utc).isoformat(),
        generation_mode="historical",
        facts=facts,
        strategy_rows=rows,
        comparisons=comparisons,
        verdict=verdict,
        causes=causes,
        omitted_causes=omitted,
        predictions=[],
        data_quality={
            "baseline_stability": "unknown",
            "flags": flags,
            "historical_record": True,
        },
        rules_hash=rules_hash(),
    )
    return record.as_dict()
