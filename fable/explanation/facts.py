"""Normalize a loaded experiment into ``fable.explanation/1`` facts.

Every fact states where its value came from (``source``), how it was obtained
(``method``) and where in the stored record it lives (``evidence_ref``).
Derived facts list the facts they were computed from. Estimated facts name the
analytical model that produced them. Anything the run did not record becomes
``unavailable`` with a reason; nothing is substituted from the current machine.

Fact keys follow the historical builder's names (``m``, ``grid_x``,
``baseline_median_ms``, ...) so a Phase 3 record and a Phase 1 record describe
the same quantity with the same key.
"""

from __future__ import annotations

from fable.explanation.evidence_loader import LoadedExperiment
from fable.explanation.models import Fact
from fable.explanation.validate import ExplanationError

DTYPE_BYTES = {"float32": 4, "float16": 2, "bfloat16": 2}
TRAFFIC_MODEL = "traffic_v1"


def _cdiv(a: int, b: int) -> int:
    return -(-int(a) // int(b))


def _number(value) -> float | int | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return value


class FactBuilder:
    def __init__(self) -> None:
        self.facts: list[Fact] = []
        self.index: dict[str, Fact] = {}

    def add(self, key: str, value, label: str, *, unit=None, source=None, method=None,
            ref=None, inputs=None, model=None, reason=None) -> None:
        if key in self.index:
            raise ExplanationError("facts", f"duplicate fact key {key!r}")
        fact = Fact(
            key=key, value=value, label=label, unit=unit, source=source, method=method,
            evidence_ref=ref, inputs=inputs, model=model, reason=reason,
        )
        self.facts.append(fact)
        self.index[key] = fact

    def measured(self, key, value, *, unit=None, source, method, ref=None):
        self.add(key, value, "measured", unit=unit, source=source, method=method, ref=ref)

    def derived(self, key, value, *, unit=None, source, method, inputs, ref=None):
        self.add(key, value, "derived", unit=unit, source=source, method=method,
                 ref=ref, inputs=list(inputs))

    def estimated(self, key, value, *, unit=None, source, method, model, ref=None):
        self.add(key, value, "estimated", unit=unit, source=source, method=method,
                 ref=ref, model=model)

    def unavailable(self, key, *, unit=None, source, method=None, ref=None, reason):
        self.add(key, None, "unavailable", unit=unit, source=source, method=method,
                 ref=ref, reason=reason)


def _workload_facts(builder: FactBuilder, loaded: LoadedExperiment) -> None:
    dims = loaded.dims
    workload = loaded.workload
    for key, axis in (("m", "M"), ("k", "K"), ("h", "H"), ("n", "N")):
        builder.measured(key, int(dims[axis]), unit="elements", source="experiment.workload",
                         method="declared workload shape", ref=f"/workload/dims/{axis}")
    dtype = workload.get("dtype")
    if dtype:
        builder.measured("dtype", dtype, source="experiment.workload",
                         method="dtype requested for the workload", ref="/workload/dtype")
    else:
        builder.unavailable("dtype", source="experiment.workload",
                            reason="the workload dtype was not recorded")
    if workload.get("activation") is not None:
        builder.measured("activation", workload["activation"], source="experiment.workload",
                         method="declared activation", ref="/workload/activation")


def _config_facts(builder: FactBuilder, loaded: LoadedExperiment) -> None:
    config = loaded.config or {}
    for key in ("BLOCK_M", "BLOCK_N", "BLOCK_H", "BLOCK_K", "num_warps", "num_stages"):
        value = _number(config.get(key))
        if isinstance(value, int):
            builder.measured(key.lower(), value, source="experiment.config",
                             method="tuning configuration", ref=f"/config/{key}")
        else:
            builder.unavailable(key.lower(), source="experiment.config",
                                reason=f"{key} was not recorded for this run")


def _geometry_facts(builder: FactBuilder, loaded: LoadedExperiment) -> None:
    path = loaded.paths.get(loaded.primary_path)
    geometry = (path.geometry if path else {}) or {}
    block_m = builder.index.get("block_m")
    block_n = builder.index.get("block_n")
    if loaded.kernel == "fused_mlp" and geometry.get("available"):
        grid = geometry.get("grid") or []
        if len(grid) == 2:
            builder.derived("grid_x", int(grid[0]), unit="programs", source="strategy evidence: geometry",
                            method=geometry.get("derivation") or "ceil(M / BLOCK_M)",
                            inputs=["m", "block_m"], ref="/evidence/geometry/grid")
            builder.derived("grid_y", int(grid[1]), unit="programs", source="strategy evidence: geometry",
                            method=geometry.get("derivation") or "ceil(N / BLOCK_N)",
                            inputs=["n", "block_n"], ref="/evidence/geometry/grid")
    elif (
        loaded.kernel == "fused_mlp"
        and block_m is not None and block_n is not None
        and isinstance(block_m.value, int) and isinstance(block_n.value, int)
    ):
        m, n = int(loaded.dims["M"]), int(loaded.dims["N"])
        grid_x, grid_y = _cdiv(m, block_m.value), _cdiv(n, block_n.value)
        builder.derived("grid_x", grid_x, unit="programs", source="triton_ops grid",
                        method=f"ceil(M / BLOCK_M) = ceil({m} / {block_m.value})",
                        inputs=["m", "block_m"])
        builder.derived("grid_y", grid_y, unit="programs", source="triton_ops grid",
                        method=f"ceil(N / BLOCK_N) = ceil({n} / {block_n.value})",
                        inputs=["n", "block_n"])

    if "grid_x" in builder.index and "grid_y" in builder.index:
        builder.derived("grid_programs", builder.index["grid_x"].value * builder.index["grid_y"].value,
                        unit="programs", source="triton_ops grid", method="grid_x * grid_y",
                        inputs=["grid_x", "grid_y"], ref="/evidence/geometry/programs")
        builder.derived("n_tiles", builder.index["grid_y"].value, unit="tiles",
                        source="triton_ops grid", method="ceil(N / BLOCK_N), the number of output tiles",
                        inputs=["n", "block_n"], ref="/evidence/geometry/n_tiles")
    else:
        reason = geometry.get("reason") or "BLOCK_M / BLOCK_N were not recorded"
        for key, unit in (("grid_x", "programs"), ("grid_y", "programs"),
                          ("grid_programs", "programs"), ("n_tiles", "tiles")):
            builder.unavailable(key, unit=unit, source="strategy evidence: geometry", reason=reason)


def _hardware_facts(builder: FactBuilder, loaded: LoadedExperiment) -> None:
    environment = loaded.environment or {}
    for key, ref in (("gpu_name", "/environment/gpu_name"),
                     ("compute_capability", "/environment/compute_capability"),
                     ("driver_version", "/environment/driver_version")):
        if environment.get(key):
            builder.measured(key, environment[key], source="environment",
                             method="probe snapshot recorded with the run", ref=ref)
    sm_count = environment.get("gpu_multiprocessor_count")
    if isinstance(sm_count, int) and not isinstance(sm_count, bool) and sm_count > 0:
        builder.measured("sm_count", sm_count, unit="SMs", source="environment",
                         method="device query at run time", ref="/environment/gpu_multiprocessor_count")
    else:
        builder.unavailable("sm_count", unit="SMs", source="environment",
                            reason="the benchmark environment snapshot did not record a GPU multiprocessor count")
    fingerprint = environment.get("hardware_fingerprint")
    if isinstance(fingerprint, str) and fingerprint:
        builder.measured("hardware_fingerprint", fingerprint, source="environment",
                         method="hash of hardware attributes probed at run time",
                         ref="/environment/hardware_fingerprint")
    else:
        builder.unavailable("hardware_fingerprint", source="environment",
                            reason="no hardware fingerprint was stored with this run")


def _timing_facts(builder: FactBuilder, loaded: LoadedExperiment) -> None:
    def steady_facts(prefix: str, path_name: str, *, persisted: bool) -> None:
        path = loaded.paths.get(path_name)
        steady = path.steady if path else None
        if path is None or not path.available:
            for suffix, unit in (("median", "ms"), ("p10", "ms"), ("p90", "ms")):
                builder.unavailable(f"{prefix}_{suffix}_ms", unit=unit,
                                    source=f"strategy evidence: {path_name}",
                                    reason=f"the {path_name} strategy was not measured")
            builder.unavailable(f"{prefix}_samples_n", source=f"strategy evidence: {path_name}",
                                reason=f"the {path_name} strategy was not measured")
            return
        median = steady["median_ms"]
        builder.measured(f"{prefix}_median_ms", median, unit="ms",
                         source=f"strategy evidence: {path_name}",
                         method=f"median of {steady.get('n') or 'recorded'} steady-state samples",
                         ref=f"/evidence/{path_name}/steady_state/median_ms")
        if persisted and steady.get("p10_ms") is not None:
            builder.measured(f"{prefix}_p10_ms", steady["p10_ms"], unit="ms",
                             source=f"strategy evidence: {path_name}",
                             method="10th percentile of the steady-state samples",
                             ref=f"/evidence/{path_name}/steady_state/p10_ms")
            builder.measured(f"{prefix}_p90_ms", steady["p90_ms"], unit="ms",
                             source=f"strategy evidence: {path_name}",
                             method="90th percentile of the steady-state samples",
                             ref=f"/evidence/{path_name}/steady_state/p90_ms")
            builder.measured(f"{prefix}_samples_n", steady["n"], source=f"strategy evidence: {path_name}",
                             method="number of steady-state samples",
                             ref=f"/evidence/{path_name}/steady_state/samples_n")
        else:
            for suffix in ("p10_ms", "p90_ms"):
                builder.unavailable(f"{prefix}_{suffix}", unit="ms",
                                    source=f"strategy evidence: {path_name}",
                                    reason="per-iteration samples were not persisted with this run")
            builder.unavailable(f"{prefix}_samples_n", source=f"strategy evidence: {path_name}",
                                reason="per-iteration samples were not persisted with this run")

    live = loaded.generation_mode == "live"
    steady_facts("baseline", "pytorch_eager", persisted=live)
    steady_facts("fused_single", "fused_single", persisted=live)
    if "block_pipeline" in loaded.paths:
        steady_facts("block", "block_pipeline", persisted=live)

    primary = loaded.paths.get(loaded.primary_path)
    first_call = primary.first_call_ms if primary else None
    if first_call is not None:
        ref = f"/evidence/{loaded.primary_path}/first_call/first_call_ms" if live else "/result/compile_time_ms"
        builder.measured("first_call_ms", first_call, unit="ms", source="engine first-call timer",
                         method="first forward call, including Triton compilation", ref=ref)
    else:
        builder.unavailable("first_call_ms", unit="ms", source="engine first-call timer",
                            reason="the first call was not timed for this run")

    block = loaded.paths.get("block_pipeline")
    if (
        loaded.primary_path != "block_pipeline"
        and block is not None
        and block.first_call_ms is not None
    ):
        builder.measured("block_first_call_ms", block.first_call_ms, unit="ms",
                         source="engine first-call timer",
                         method="first forward call of the block pipeline, including compilation",
                         ref="/evidence/block_pipeline/first_call/first_call_ms")

    builder.unavailable("compile_cache_hit", source="strategy evidence: steady_state",
                        reason="FABLE does not inspect Triton's compilation-cache state; the cache state is unknown")
    builder.unavailable("launch_overhead_ms", unit="ms", source="benchmark harness",
                        reason="no dedicated launch-overhead measurement exists; first-call timing cannot be decomposed")
    builder.unavailable("compile_only_ms", unit="ms", source="engine first-call timer",
                        reason="compilation is not separated from the first execution")


def _compiler_facts(builder: FactBuilder, loaded: LoadedExperiment) -> None:
    path = loaded.paths.get(loaded.primary_path)
    kernels = list(path.kernels) if path else []
    snapshot = kernels[0] if kernels else {}
    source_hash = snapshot.get("source_sha256")
    if isinstance(source_hash, str) and source_hash:
        builder.measured("kernel_source_hash", source_hash, source="strategy evidence: kernel snapshot",
                         method="sha256 of the kernel source captured after this strategy's first execution",
                         ref="/evidence/kernels/0/source_sha256")
        builder.measured("kernel_source_kernel", snapshot.get("kernel") or loaded.kernel,
                         source="strategy evidence: kernel snapshot",
                         method="kernel identity recorded with the source hash",
                         ref="/evidence/kernels/0/kernel")
    else:
        builder.unavailable("kernel_source_hash", source="strategy evidence: kernel snapshot",
                            reason="kernel source was not hashed when the run was stored")
    metadata = snapshot.get("metadata") or {}
    correspondence = snapshot.get("config_correspondence")
    for key in ("n_regs", "n_spills", "shared_memory_bytes", "num_warps_compiled"):
        stored_key = "num_warps" if key == "num_warps_compiled" else key
        value = metadata.get(stored_key)
        if isinstance(value, int) and not isinstance(value, bool):
            builder.measured(key, value, unit="bytes" if key == "shared_memory_bytes" else None,
                             source="strategy evidence: compiled metadata",
                             method=snapshot.get("metadata_source") or "Triton compiled metadata",
                             ref=f"/evidence/kernels/0/metadata/{stored_key}")
        else:
            builder.unavailable(key, unit="bytes" if key == "shared_memory_bytes" else None,
                                source="strategy evidence: compiled metadata",
                                reason="Triton did not report this value for the compiled variant")
    if correspondence == "verified":
        builder.measured("config_correspondence", "verified",
                         source="strategy evidence: kernel snapshot",
                         method="compiled variant matched to the measured configuration")
    else:
        builder.unavailable("config_correspondence", source="strategy evidence: kernel snapshot",
                            reason=snapshot.get("config_correspondence_reason")
                            or "compiled metadata cannot be matched to the measured configuration")


def _correctness_facts(builder: FactBuilder, loaded: LoadedExperiment) -> None:
    primary = loaded.paths.get(loaded.primary_path)
    correctness = (primary.correctness if primary else None) or loaded.correctness or {}
    if isinstance(correctness.get("allclose"), bool):
        builder.measured("allclose", correctness["allclose"], source="correctness gate",
                         method="tolerance comparison against the PyTorch reference",
                         ref=f"/evidence/{loaded.primary_path}/correctness/allclose")
    else:
        builder.unavailable("allclose", source="correctness gate",
                            reason="no correctness result was stored with this run")
    if isinstance(correctness.get("max_abs_error"), (int, float)):
        builder.measured("max_abs_error", float(correctness["max_abs_error"]),
                         source="correctness gate", method="max |reference - candidate|",
                         ref=f"/evidence/{loaded.primary_path}/correctness/max_abs_error")
    block = loaded.paths.get("block_pipeline")
    if block is not None and block.correctness is not None and isinstance(block.correctness.get("allclose"), bool):
        builder.measured("block_allclose", block.correctness["allclose"], source="correctness gate",
                         method="tolerance comparison for the block pipeline",
                         ref="/evidence/block_pipeline/correctness/allclose")


def _gap_facts(builder: FactBuilder, loaded: LoadedExperiment) -> None:
    builder.unavailable("execution_dtype", source="kernel runtime",
                        reason="the dtype actually used by the compiled kernel was not observed; only the requested dtype is recorded")
    builder.unavailable("achieved_occupancy_pct", unit="%", source="profiler",
                        reason="no profiler occupancy measurement exists")
    builder.unavailable("profiler_traffic_bytes", unit="bytes", source="profiler",
                        reason="no profiler memory-traffic measurement exists")
    builder.unavailable("l2_hit_rate", source="profiler",
                        reason="no profiler cache measurement exists")
    builder.unavailable("dram_throughput_pct", unit="%", source="profiler",
                        reason="no profiler memory-throughput measurement exists")


def _traffic_facts(builder: FactBuilder, loaded: LoadedExperiment) -> None:
    dtype = loaded.workload.get("dtype") or "float32"
    bytes_per_element = DTYPE_BYTES.get(dtype, 4)
    m, h = int(loaded.dims["M"]), int(loaded.dims["H"])
    builder.estimated("intermediate_bytes_single", 0, unit="bytes", source="analysis.memory",
                      method=f"the fused kernel keeps the hidden activation in registers "
                             f"(dtype {dtype}), so no intermediate is written to global memory",
                      model=TRAFFIC_MODEL)
    block = loaded.paths.get("block_pipeline")
    if block is not None and block.available:
        total = 2 * m * h * bytes_per_element
        builder.estimated("intermediate_bytes_block", total, unit="bytes", source="analysis.memory",
                          method=f"2 * M * H * {bytes_per_element} = {total} bytes written and read",
                          model=TRAFFIC_MODEL)
    else:
        builder.unavailable("intermediate_bytes_block", unit="bytes", source="analysis.memory",
                            reason="the block pipeline was not measured, so its traffic is not modelled")


def build_facts(loaded: LoadedExperiment) -> tuple[list[Fact], dict[str, Fact]]:
    builder = FactBuilder()
    _workload_facts(builder, loaded)
    _config_facts(builder, loaded)
    _geometry_facts(builder, loaded)
    _hardware_facts(builder, loaded)
    _timing_facts(builder, loaded)
    _compiler_facts(builder, loaded)
    _correctness_facts(builder, loaded)
    _gap_facts(builder, loaded)
    _traffic_facts(builder, loaded)
    return builder.facts, builder.index
