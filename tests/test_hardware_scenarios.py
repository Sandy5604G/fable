"""Hardware intelligence scenario tests.

All probes are mocked, so this suite passes on a machine without CUDA. The
optional real-GPU integration suite lives in ``test_hardware_integration.py``.

Each scenario asserts what FABLE claims (and refuses to claim) for a given
runtime: CPU-only hosts, NVIDIA Triton, missing Triton, non-NVIDIA vendors,
multi-GPU selection, memory/precision fallbacks and invalid requests.
"""

from __future__ import annotations

from unittest.mock import patch

import pytest

from fable.core.errors import BackendUnavailableError
from fable.hardware import selector
from fable.hardware.compatibility import build_capabilities, build_issues, plan_execution
from fable.hardware.models import (
    CpuInfo,
    DeploymentInfo,
    DeviceInfo,
    HardwareSnapshot,
    Selection,
    SoftwareInfo,
)

GIB = 2**30


def make_device(
    device_id: str = "cuda:0",
    *,
    vendor: str = "NVIDIA",
    status: str = "available",
    name: str = "Mock Accelerator",
    free: int | None = 6 * GIB,
    total: int | None = 8 * GIB,
    precisions: tuple[str, ...] = ("float32", "float16", "bfloat16"),
    triton_status: str = "verified",
    cc: str | None = "8.6",
) -> DeviceInfo:
    return DeviceInfo(
        device_id=device_id,
        device_type="cuda",
        status=status,
        name=name,
        vendor=vendor,
        architecture="mock-arch",
        compute_capability=cc,
        total_memory_bytes=total,
        free_memory_bytes=free,
        multiprocessor_count=32,
        supported_precisions=list(precisions),
        triton_status=triton_status,
    )


def make_cpu(
    *,
    available: int | None = 16 * GIB,
    precisions: tuple[str, ...] = ("float32", "float16", "bfloat16"),
) -> CpuInfo:
    return CpuInfo(
        status="available",
        name="Mock CPU",
        architecture="x86_64",
        physical_cores=8,
        logical_cores=16,
        total_memory_bytes=32 * GIB,
        available_memory_bytes=available,
        supported_precisions=list(precisions),
    )


def make_software(*, triton: bool = True, cuda_count: int = 1) -> SoftwareInfo:
    return SoftwareInfo(
        os="Linux",
        os_release="mock",
        machine="x86_64",
        python_version="3.12",
        torch_version="2.9.1",
        torch_cuda_build="12.8" if cuda_count else None,
        triton_version="3.9.0" if triton else None,
        triton_installed=triton,
        driver_version="999.00",
        cuda_available=bool(cuda_count),
        cuda_device_count=cuda_count,
    )


def make_snapshot(
    devices: list[DeviceInfo],
    *,
    selected: str | None = None,
    requested: str | None = None,
    cpu: CpuInfo | None = None,
    software: SoftwareInfo | None = None,
) -> HardwareSnapshot:
    if selected is None:
        selected = devices[0].device_id if devices else "cpu"
    selection = Selection(
        requested=requested or selected,
        selected_device=selected,
        reason="mock selection",
        fallback_used=False,
        candidates=["cpu", *[device.device_id for device in devices]],
    )
    snapshot = HardwareSnapshot(
        selection=selection,
        devices=devices,
        cpu=cpu or make_cpu(),
        software=software or make_software(cuda_count=len(devices)),
        deployment=DeploymentInfo(mode="server", execution_host="backend"),
    )
    snapshot.capabilities = build_capabilities(snapshot)
    snapshot.issues = build_issues(snapshot)
    return snapshot


def run_plan(snapshot: HardwareSnapshot, requested: str | None = None, **kwargs):
    """Run plan_execution against a fake snapshot without touching real probes."""

    def fake_select(requested_arg=None, *, reason_prefix=""):
        selection = snapshot.selection
        return Selection(
            requested_arg or selection.requested,
            selection.selected_device,
            reason_prefix + selection.reason,
            selection.fallback_used,
            list(selection.candidates),
        )

    with patch("fable.hardware.compatibility.select", fake_select):
        return plan_execution(requested, snapshot=snapshot, **kwargs)


@pytest.fixture(autouse=True)
def _reset_override():
    selector.clear_override()
    yield
    selector.clear_override()


# 1 ---------------------------------------------------------------------------
def test_cpu_only_machine_reports_reference_execution():
    snapshot = make_snapshot([], selected="cpu", software=make_software(triton=False, cuda_count=0))
    backends = snapshot.capabilities["backends"]
    assert backends["triton_cuda"]["status"] == "unavailable"
    assert backends["pytorch_cuda"]["status"] == "unavailable"
    assert backends["pytorch_cpu"]["status"] == "available"

    plan = run_plan(snapshot)
    assert plan.mode == "cpu_reference"
    assert plan.feasible is True
    assert plan.selected_device == "cpu"
    assert plan.error is None
    assert not plan.warnings
    assert any("CPU is the selected execution device" in reason for reason in plan.reasons)


# 2 ---------------------------------------------------------------------------
def test_nvidia_cuda_with_verified_triton_plans_fusion():
    snapshot = make_snapshot([make_device()])
    assert snapshot.capabilities["backends"]["triton_cuda"]["status"] == "available"

    plan = run_plan(snapshot)
    assert plan.mode == "triton_cuda"
    assert plan.backend == "triton"
    assert plan.feasible is True
    assert plan.selected_device == "cuda:0"


# 3 ---------------------------------------------------------------------------
def test_installed_but_untested_triton_is_still_runnable_for_nvidia():
    snapshot = make_snapshot([make_device(triton_status="installed_untested")])
    backend = snapshot.capabilities["backends"]["triton_cuda"]
    assert backend["status"] == "available"
    assert backend["compilation"] == "installed_untested"

    plan = run_plan(snapshot)
    assert plan.mode == "triton_cuda"


# 4 ---------------------------------------------------------------------------
def test_missing_triton_never_claims_fused_execution():
    snapshot = make_snapshot([make_device()], software=make_software(triton=False))
    assert snapshot.capabilities["backends"]["triton_cuda"]["status"] == "unavailable"

    plan = run_plan(snapshot)
    assert plan.mode == "pytorch_cuda"
    assert plan.feasible is True
    assert plan.fallback == "pytorch_cuda"
    assert plan.error and plan.error["code"] == "triton_unavailable"


# 5 ---------------------------------------------------------------------------
def test_non_nvidia_vendor_is_reported_untested_not_supported():
    snapshot = make_snapshot([make_device(vendor="AMD", name="Mock ROCm Device")])
    backend = snapshot.capabilities["backends"]["triton_cuda"]
    assert backend["status"] == "untested"

    plan = run_plan(snapshot)
    assert plan.mode == "pytorch_cuda"
    assert "triton_cuda" not in plan.available_strategies
    assert plan.error and plan.error["code"] == "triton_backend_untested"


# 6 ---------------------------------------------------------------------------
def test_auto_selection_prefers_most_free_memory_not_index_zero():
    devices = [
        make_device("cuda:0", free=2 * GIB),
        make_device("cuda:1", free=7 * GIB),
    ]
    with patch("fable.hardware.selector.probe_cuda_devices", return_value=devices):
        selection = selector.select(None)
    assert selection.selected_device == "cuda:1"
    assert selection.candidates == ["cpu", "cuda:0", "cuda:1"]


# 7 ---------------------------------------------------------------------------
def test_explicit_device_selection_is_validated():
    devices = [make_device("cuda:0"), make_device("cuda:1")]
    with patch("fable.hardware.selector.probe_cuda_devices", return_value=devices):
        assert selector.select("cuda:0").selected_device == "cuda:0"
        assert selector.select("cpu").selected_device == "cpu"
        with pytest.raises(BackendUnavailableError):
            selector.select("cuda:7")


# 8 ---------------------------------------------------------------------------
def test_invalid_device_request_returns_structured_error():
    cpu_snapshot = make_snapshot([], selected="cpu")

    def real_select(requested=None, *, reason_prefix=""):
        if requested in (None, "auto", "cpu"):
            return Selection("cpu", "cpu", "mock cpu", False, ["cpu"])
        raise BackendUnavailableError(f"{requested} is not available")

    with patch("fable.hardware.compatibility.select", real_select), patch(
        "fable.hardware.compatibility.snapshot_for", return_value=cpu_snapshot
    ):
        plan = plan_execution("cuda:7")
    assert plan.mode == "unsupported"
    assert plan.feasible is False
    assert plan.error and plan.error["code"] == "invalid_device"
    assert plan.error["fallback"] == "cpu"


# 9 ---------------------------------------------------------------------------
def test_explicit_cpu_selection_on_gpu_host_has_no_false_unavailable_warning():
    snapshot = make_snapshot([make_device()], selected="cpu", requested="cpu")
    plan = run_plan(snapshot, requested="cpu")
    assert plan.mode == "cpu_reference"
    assert plan.feasible is True
    assert not plan.warnings
    assert any("explicitly" in reason.lower() or "selected execution device" in reason.lower() for reason in plan.reasons)


# 10 --------------------------------------------------------------------------
def test_unsupported_precision_falls_back_without_silent_conversion():
    device = make_device(precisions=("float32",))
    snapshot = make_snapshot([device])
    plan = run_plan(snapshot, dtype="float16")
    assert plan.mode == "cpu_reference"
    assert plan.selected_device == "cpu"
    assert plan.error and plan.error["code"] == "unsupported_precision"
    assert plan.error["fallback"] == "cpu_reference"


# 11 --------------------------------------------------------------------------
def test_insufficient_device_memory_falls_back_to_cpu():
    device = make_device(free=1 * GIB, total=8 * GIB)
    snapshot = make_snapshot([device], cpu=make_cpu(available=16 * GIB))
    required = int(1.5 * GIB)  # above 0.85 * 1 GiB budget
    plan = run_plan(snapshot, dtype="float32", required_bytes=required)
    assert plan.mode == "cpu_reference"
    assert plan.feasible is True
    assert plan.fallback == "cpu_reference"
    assert plan.error and plan.error["code"] == "insufficient_memory"


# 12 --------------------------------------------------------------------------
def test_insufficient_memory_everywhere_is_unsupported():
    device = make_device(free=1 * GIB)
    snapshot = make_snapshot([device], cpu=make_cpu(available=1 * GIB))
    plan = run_plan(snapshot, dtype="float32", required_bytes=4 * GIB)
    assert plan.mode == "unsupported"
    assert plan.feasible is False
    assert plan.error and plan.error["code"] == "insufficient_memory"
    assert plan.error["fallback"] is None


# 13 --------------------------------------------------------------------------
def test_unknown_free_memory_warns_instead_of_inventing_a_number():
    snapshot = make_snapshot([make_device(free=None)])
    plan = run_plan(snapshot)
    assert plan.mode == "triton_cuda"
    assert plan.free_bytes is None
    assert plan.warnings


# 14 --------------------------------------------------------------------------
def test_analysis_only_is_available_on_cpu_only_hosts():
    snapshot = make_snapshot([], selected="cpu")
    plan = run_plan(snapshot, analysis_only=True)
    assert plan.mode == "analysis_only"
    assert plan.feasible is True
    assert plan.backend == "pytorch"


# 15 --------------------------------------------------------------------------
def test_capability_integrations_do_not_claim_unimplemented_backends():
    snapshot = make_snapshot([make_device(vendor="AMD")])
    caps = snapshot.capabilities
    assert caps["integrations"]["amd_rocm_triton"] == "untested"
    assert caps["integrations"]["apple_silicon"] == "unsupported"
    assert caps["integrations"]["intel_xpu"] == "not_implemented"
    assert caps["integrations"]["arbitrary_user_code_execution"].startswith("not_implemented")
    assert caps["device_selection"]["multi_device_parallel"] is False
    assert all(entry["status"] == "untested" for entry in caps["kernels"].values())


# 16 --------------------------------------------------------------------------
def test_runtime_override_applies_to_auto_requests_but_not_explicit_devices():
    devices = [make_device()]
    with patch("fable.hardware.selector.probe_cuda_devices", return_value=devices):
        selector.set_override("cpu")
        assert selector.select("auto").selected_device == "cpu"
        assert selector.select(None).selected_device == "cpu"
        assert selector.select("cuda:0").selected_device == "cuda:0"


# 17 --------------------------------------------------------------------------
def test_unknown_shared_memory_limit_is_not_invented():
    from fable.analysis import occupancy

    class FakeGpu:
        available = True
        device_index = 0
        shared_memory_per_block = None
        shared_memory_per_block_optin = None

    with patch.object(occupancy, "get_gpu_info", return_value=FakeGpu()), patch.object(
        occupancy, "last_compiled_metadata", return_value=None
    ):
        assert occupancy.shared_memory_limit() is None
        report = occupancy.occupancy_report({"BLOCK_M": 16, "BLOCK_N": 64, "BLOCK_H": 64, "BLOCK_K": 32}, "float32")
    assert report["shared_memory_limit_bytes"] is None
    assert report["blocks_per_sm_by_shared_memory"] is None
    assert any("unknown" in note for note in report["notes"])


# 18 --------------------------------------------------------------------------
def test_cuda_build_without_visible_device_is_diagnosed():
    software = make_software(cuda_count=0)
    software.torch_cuda_build = "12.8"
    software.cuda_available = False
    snapshot = make_snapshot([], selected="cpu", software=software)
    codes = [issue.code for issue in snapshot.issues]
    assert "cuda_unavailable" in codes
    assert "no_accelerator" in codes

    plan = run_plan(snapshot)
    assert plan.mode == "cpu_reference"
    assert plan.feasible is True


# 19 --------------------------------------------------------------------------
def test_cpu_only_install_does_not_claim_a_cuda_problem():
    snapshot = make_snapshot([], selected="cpu", software=make_software(triton=False, cuda_count=0))
    codes = [issue.code for issue in snapshot.issues]
    assert "no_accelerator" in codes
    assert "cuda_unavailable" not in codes


# 20 --------------------------------------------------------------------------
def test_auto_selection_is_memory_based_and_vendor_gates_triton():
    amd = make_device("cuda:0", vendor="AMD", name="Mock ROCm", free=7 * GIB)
    nvidia = make_device("cuda:1", vendor="NVIDIA", name="Mock CUDA", free=2 * GIB)

    with patch("fable.hardware.selector.probe_cuda_devices", return_value=[amd, nvidia]):
        assert selector.select(None).selected_device == "cuda:0"

    amd_snapshot = make_snapshot([amd, nvidia], selected="cuda:0")
    assert run_plan(amd_snapshot).error["code"] == "triton_backend_untested"

    nvidia_snapshot = make_snapshot([amd, nvidia], selected="cuda:1")
    assert run_plan(nvidia_snapshot, requested="cuda:1").mode == "triton_cuda"


# 21 --------------------------------------------------------------------------
def test_benchmark_records_backend_metadata_separate_from_timing():
    from fable.benchmark.harness import measure

    result = measure(
        lambda: None,
        label="noop",
        device="cpu",
        warmup=0,
        reps=2,
        backend="pytorch",
        dims={"M": 8, "K": 16},
        dtype="float32",
        config={"BLOCK_M": 16},
        compile_time_ms=1.5,
        first_call_ms=0.5,
    )
    payload = result.as_dict(include_samples=False)
    assert payload["backend"] == "pytorch"
    assert payload["dims"] == {"M": 8, "K": 16}
    assert payload["dtype"] == "float32"
    assert payload["config"] == {"BLOCK_M": 16}
    assert payload["compile_time_ms"] == 1.5
    assert payload["first_call_ms"] == 0.5
    assert payload["environment"]["schema"] == "fable.benchmark.environment/1"
    assert any("perf_counter" in note for note in payload["notes"])


# 22 --------------------------------------------------------------------------
def test_background_job_errors_are_structured():
    from fable.api.jobs import classify_error
    from fable.core.errors import BackendUnavailableError, CompilationError, CorrectnessError

    assert classify_error(CompilationError("bad config"))["code"] == "kernel_compilation_failed"
    assert classify_error(CorrectnessError("mismatch"))["code"] == "correctness_failed"
    assert classify_error(BackendUnavailableError("no cuda:9"))["code"] == "backend_unavailable"
    assert classify_error(MemoryError("CUDA out of memory"))["code"] == "insufficient_memory"
    assert classify_error(TimeoutError("too slow"))["code"] == "benchmark_timeout"
    assert classify_error(ValueError("M must be >= 1"))["code"] == "invalid_configuration"
    detail = classify_error(RuntimeError("boom"))
    assert detail["code"] == "internal_error"
    assert detail["suggested_action"]


# 23 --------------------------------------------------------------------------
def test_remote_deployment_labels_execution_host_as_backend(monkeypatch):
    from fable.hardware.detector import _deployment_info

    monkeypatch.setenv("FABLE_DEPLOYMENT", "remote")
    info = _deployment_info()
    assert info["mode"] == "remote"
    assert info["execution_host"] == "backend"
