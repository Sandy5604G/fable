"""Capability discovery and execution planning.

A plan is derived from probes of the actual runtime: device availability,
installed backends, precision support, memory headroom and the requested
workload. Unsupported requests return a structured error with a fallback that is
actually implemented.
"""

from __future__ import annotations

from fable.config import settings
from fable.core.errors import BackendUnavailableError
from fable.hardware.detector import (
    probe_cuda_devices,
    static_snapshot,
    triton_installed,
)
from fable.hardware.models import (
    DeploymentInfo,
    ExecutionPlan,
    HardwareSnapshot,
    Issue,
    Selection,
)
from fable.hardware.selector import select

IMPLEMENTED_KERNELS = (
    "fused_mlp",
    "matmul",
    "gated_elementwise",
    "activation",
    "softmax",
    "layernorm",
)
PRECISIONS = ("float32", "float16", "bfloat16")


def _backend_entries(snapshot: HardwareSnapshot) -> dict:
    selected = snapshot.selected()
    selected_id = selected.device_id if selected else None
    triton = snapshot.software.triton_installed
    cuda_ready = selected is not None and selected.device_type == "cuda" and selected.status == "available"
    # FABLE's Triton kernels are only validated on NVIDIA CUDA. A different vendor
    # exposing the same torch.cuda API (e.g. ROCm) is reported as untested, never
    # as supported.
    vendor_ready = cuda_ready and selected.vendor == "NVIDIA"
    triton_ready = bool(vendor_ready and triton)
    verified = bool(cuda_ready and selected and selected.triton_status == "verified" and vendor_ready)
    if cuda_ready and not vendor_ready:
        reason = (
            f"Device vendor is {selected.vendor or 'unknown'}; FABLE's Triton kernels are only "
            "validated on NVIDIA CUDA, so this backend is untested here."
        )
    elif verified:
        reason = "CUDA device available and Triton installed; kernel compilation is verified by prior runs."
    elif triton_ready:
        reason = "CUDA device available and Triton installed; no FABLE kernel has been compiled on this device yet."
    elif cuda_ready and not triton:
        reason = "Triton is not installed, so Triton kernels cannot run."
    else:
        reason = "No usable CUDA device selected."
    triton_status = "available" if triton_ready else ("untested" if cuda_ready and triton else "unavailable")
    return {
        "triton_cuda": {
            "status": triton_status,
            "compilation": "verified" if verified else ("installed_untested" if triton_ready else triton_status),
            "device": selected_id,
            "reason": reason,
        },
        "pytorch_cuda": {
            "status": "available" if cuda_ready else "unavailable",
            "device": selected_id,
            "reason": "PyTorch can run the reference model on the selected CUDA device."
            if cuda_ready
            else "No usable CUDA device selected.",
        },
        "pytorch_cpu": {
            "status": "available",
            "device": "cpu",
            "reason": "PyTorch CPU execution is always available and is used as an explicit fallback.",
        },
    }


def build_capabilities(snapshot: HardwareSnapshot) -> dict:
    devices = snapshot.devices
    selected = snapshot.selected()
    precision_cuda = {p: False for p in PRECISIONS}
    for device in devices:
        if device.status != "available":
            continue
        for precision in device.supported_precisions:
            if precision in precision_cuda:
                precision_cuda[precision] = True
    precision_cpu = {p: (p in snapshot.cpu.supported_precisions) for p in PRECISIONS}
    backends = _backend_entries(snapshot)
    triton_status = backends["triton_cuda"]["status"]
    return {
        "schema": "fable.capabilities/1",
        "selected_device": selected.device_id if selected else None,
        "backends": backends,
        "precisions": {
            precision: {
                "cuda": precision_cuda[precision],
                "cpu": precision_cpu[precision],
            }
            for precision in PRECISIONS
        },
        "kernels": {
            name: {
                "implemented": True,
                "requires": "cuda+triton",
                "status": (
                    "runnable"
                    if triton_status == "available"
                    else ("untested" if triton_status == "untested" else "unavailable")
                ),
            }
            for name in IMPLEMENTED_KERNELS
        },
        "device_selection": {
            "auto": True,
            "cpu": True,
            "cuda": bool(devices),
            "multi_device_parallel": False,
            "note": "FABLE executes on one device; it does not distribute a workload across GPUs.",
        },
        "integrations": {
            "cpu_pytorch_reference": "available",
            "full_graph_fusion": "available_on_triton_cuda",
            "partial_graph_execution": "not_implemented",
            "arbitrary_user_code_execution": "not_implemented_and_intentional",
            "amd_rocm_triton": "untested",
            "apple_silicon": "unsupported",
            "intel_xpu": "not_implemented",
        },
    }


def build_issues(snapshot: HardwareSnapshot) -> list[Issue]:
    issues: list[Issue] = []
    selected = snapshot.selected()
    if snapshot.software.torch_cuda_build and not snapshot.software.cuda_available:
        issues.append(
            Issue(
                "cuda_unavailable",
                "error",
                f"PyTorch is a CUDA build ({snapshot.software.torch_cuda_build}) but no CUDA device is "
                "available. The driver, device visibility or runtime may be missing.",
                {
                    "fallback": "pytorch_cpu",
                    "suggested_action": "Check the driver and CUDA_VISIBLE_DEVICES, then re-probe.",
                },
            )
        )
    if not snapshot.devices:
        issues.append(
            Issue(
                "no_accelerator",
                "info",
                "No CUDA device was detected. FABLE can analyze models and run PyTorch CPU references; "
                "Triton fusion is unavailable.",
                {"fallback": "pytorch_cpu"},
            )
        )
    if snapshot.devices and selected is None:
        issues.append(
            Issue("device_selection_failed", "error", "CUDA devices exist but none could be selected.", None)
        )
    if selected is not None and selected.device_type == "cuda" and not snapshot.software.triton_installed:
        issues.append(
            Issue(
                "triton_unavailable",
                "error",
                "Triton is not installed. FABLE will not claim fused-kernel execution on this machine.",
                {"fallback": "pytorch_cuda", "suggested_action": "Install triton (triton-windows on Windows)."},
            )
        )
    if selected is not None and selected.device_type == "cuda":
        if selected.free_memory_bytes is None:
            issues.append(
                Issue(
                    "memory_unknown",
                    "warning",
                    "Free device memory could not be queried; large workloads may fail at allocation time.",
                    None,
                )
            )
        if selected.triton_status == "installed_untested":
            issues.append(
                Issue(
                    "triton_untested",
                    "info",
                    "Triton is installed but no FABLE kernel has compiled on this device in this process yet.",
                    None,
                )
            )
    return issues


def snapshot_for(selection: Selection | None = None) -> HardwareSnapshot:
    devices, cpu, software, deployment = static_snapshot()
    if selection is None:
        selection = select(None)
    snapshot = HardwareSnapshot(
        selection=selection,
        devices=devices,
        cpu=cpu,
        software=software,
        deployment=DeploymentInfo(**deployment),
    )
    snapshot.notes.extend(
        [
            "All hardware values were probed at runtime; unknown values are null.",
            "Performance and compatibility are only claimed for the measured device and backend.",
        ]
    )
    snapshot.capabilities = build_capabilities(snapshot)
    snapshot.issues = build_issues(snapshot)
    return snapshot


def _error(code: str, message: str, *, fallback: str | None, action: str | None = None, details: dict | None = None) -> dict:
    return {
        "code": code,
        "message": message,
        "details": details or {},
        "fallback_available": fallback is not None,
        "fallback": fallback,
        "suggested_action": action,
    }


def plan_execution(
    requested_device: str | None = None,
    *,
    dtype: str = "float32",
    required_bytes: int | None = None,
    requires_triton: bool = True,
    analysis_only: bool = False,
    snapshot: HardwareSnapshot | None = None,
) -> ExecutionPlan:
    try:
        selection = select(requested_device)
    except BackendUnavailableError as exc:
        snapshot = snapshot or snapshot_for(select("cpu"))
        return ExecutionPlan(
            requested_device=requested_device,
            selected_device=snapshot.selection.selected_device,
            mode="unsupported",
            backend=None,
            feasible=False,
            error=_error("invalid_device", str(exc), fallback="cpu"),
            reasons=[str(exc)],
            capabilities_used=snapshot.capabilities.get("backends", {}),
        )

    snapshot = snapshot or snapshot_for(selection)
    selected = snapshot.selected()
    selected_id = selected.device_id if selected else "cpu"
    backends = snapshot.capabilities.get("backends", {})
    strategies: list[str] = []
    if backends.get("triton_cuda", {}).get("status") == "available":
        strategies.append("triton_cuda")
    if backends.get("pytorch_cuda", {}).get("status") == "available":
        strategies.append("pytorch_cuda")
    strategies.append("cpu_reference")

    if dtype not in PRECISIONS:
        return ExecutionPlan(
            requested_device=requested_device,
            selected_device=selected_id,
            mode="unsupported",
            backend=None,
            available_strategies=strategies,
            feasible=False,
            error=_error("invalid_precision", f"Unsupported precision {dtype!r}.", fallback=None),
            reasons=[f"Supported precisions are {', '.join(PRECISIONS)}."],
            capabilities_used=backends,
        )

    plan = ExecutionPlan(
        requested_device=requested_device,
        selected_device=selected_id,
        mode="unsupported",
        backend=None,
        available_strategies=strategies,
        required_bytes=required_bytes,
        free_bytes=selected.free_memory_bytes if selected else snapshot.cpu.available_memory_bytes,
        capabilities_used=backends,
    )

    if analysis_only:
        plan.mode = "analysis_only"
        plan.backend = "pytorch"
        plan.feasible = True
        plan.reasons.append("Static analysis and FX capture do not require a GPU.")
        return plan

    if selected is None or selected.status != "available":
        plan.mode = "cpu_reference"
        plan.backend = "pytorch"
        plan.feasible = True
        plan.fallback = "cpu_reference"
        plan.selected_device = "cpu"
        if snapshot.selection.selected_device == "cpu":
            plan.reasons.append("CPU is the selected execution device; PyTorch CPU reference applies.")
        else:
            plan.warnings.append("Selected device is unavailable; CPU PyTorch reference execution only.")
        return plan

    if dtype not in selected.supported_precisions:
        plan.mode = "cpu_reference" if dtype in snapshot.cpu.supported_precisions else "unsupported"
        plan.backend = "pytorch"
        plan.feasible = plan.mode != "unsupported"
        plan.fallback = plan.mode if plan.feasible else None
        plan.selected_device = "cpu" if plan.mode == "cpu_reference" else None
        plan.error = _error(
            "unsupported_precision",
            f"{dtype} is not supported on {selected.device_id}; it will not be silently converted.",
            fallback=plan.fallback,
            details={"supported_precisions": selected.supported_precisions},
        )
        return plan

    safety = max(0.1, min(1.0, float(settings.memory_safety_fraction)))
    if required_bytes and selected.free_memory_bytes is not None:
        budget = int(selected.free_memory_bytes * safety)
        if required_bytes > budget:
            cpu_fits = (
                snapshot.cpu.available_memory_bytes is not None
                and required_bytes <= snapshot.cpu.available_memory_bytes * safety
            )
            plan.mode = "cpu_reference" if cpu_fits else "unsupported"
            plan.backend = "pytorch"
            plan.feasible = cpu_fits
            plan.fallback = "cpu_reference" if cpu_fits else None
            plan.selected_device = "cpu" if cpu_fits else None
            plan.error = _error(
                "insufficient_memory",
                f"Workload needs ~{required_bytes} bytes but only {budget} bytes of the selected device "
                f"budget are available (safety factor {safety:.2f}).",
                fallback=plan.fallback,
                action="Reduce batch/model dimensions or select a device with more free memory.",
                details={
                    "required_bytes": required_bytes,
                    "free_bytes": selected.free_memory_bytes,
                    "budget_bytes": budget,
                },
            )
            return plan

    if selected.device_type == "cuda":
        if not requires_triton:
            plan.mode = "pytorch_cuda"
            plan.backend = "pytorch"
            plan.feasible = True
            plan.reasons.append("Execution requested on CUDA without Triton fusion.")
            return plan
        if backends.get("triton_cuda", {}).get("status") == "available":
            plan.mode = "triton_cuda"
            plan.backend = "triton"
            plan.feasible = True
            plan.reasons.append(
                f"Triton {snapshot.software.triton_version or ''} can compile kernels for {selected.device_id}."
            )
            if selected.free_memory_bytes is None:
                plan.warnings.append("Free device memory is unknown; allocation failure is possible.")
            return plan
        if backends.get("triton_cuda", {}).get("status") == "untested":
            plan.mode = "pytorch_cuda"
            plan.backend = "pytorch"
            plan.feasible = True
            plan.fallback = "pytorch_cuda"
            plan.error = _error(
                "triton_backend_untested",
                f"Triton is installed but the device vendor ({selected.vendor or 'unknown'}) is not a "
                "validated FABLE backend. Fused kernels are disabled; PyTorch CUDA execution is used.",
                fallback="pytorch_cuda",
                action="Run the real-GPU integration suite before enabling Triton on this vendor.",
            )
            return plan
        plan.mode = "pytorch_cuda"
        plan.backend = "pytorch"
        plan.feasible = True
        plan.fallback = "pytorch_cuda"
        plan.error = _error(
            "triton_unavailable",
            "Triton is unavailable, so FABLE cannot execute fused kernels on this GPU. "
            "PyTorch CUDA reference execution remains available.",
            fallback="pytorch_cuda",
            action="Install Triton to enable FABLE kernels.",
        )
        return plan

    plan.mode = "cpu_reference"
    plan.backend = "pytorch"
    plan.feasible = True
    plan.fallback = "cpu_reference"
    plan.warnings.append("CPU execution uses PyTorch reference implementations, not FABLE Triton kernels.")
    return plan


def estimate_mlp_bytes(m: int, k: int, h: int, n: int, dtype: str = "float32", gated: bool = False) -> int:
    """Analytical peak working set for one MLP call (weights + activations + output)."""
    element = {"float32": 4, "float16": 2, "bfloat16": 2}.get(dtype, 4)
    weights = k * h + (k * h if gated else 0) + h * n
    activation = m * h * (2 if gated else 1)
    output = m * n
    return (weights + activation + output) * element
