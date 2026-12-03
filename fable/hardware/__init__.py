"""Hardware Intelligence Service.

Public entry points:

``hardware_snapshot()``
    Typed detection of devices, CPU, software versions, deployment mode,
    capabilities and issues for the machine running the backend.

``plan_execution(...)``
    Capability-based decision for a concrete workload and precision.

``select_device(...)`` / ``set_device_override(...)``
    Validated device selection. The frontend never decides the execution device.

Everything is probed at runtime; unavailable values are ``None`` rather than
invented numbers.
"""

from fable.hardware.compatibility import (
    IMPLEMENTED_KERNELS,
    PRECISIONS,
    build_capabilities,
    estimate_mlp_bytes,
    plan_execution,
    snapshot_for,
)
from fable.hardware.detector import (
    clear_cache,
    probe_cpu_devices,
    probe_cuda_devices,
    probe_precision,
    probe_software,
    triton_installed,
    triton_version,
)
from fable.hardware.models import (
    CpuInfo,
    DeploymentInfo,
    DeviceInfo,
    ExecutionPlan,
    HardwareSnapshot,
    Issue,
    Selection,
    SoftwareInfo,
)
from fable.hardware.selector import clear_override, get_override, resolve, select, set_override


def hardware_snapshot(*, refresh: bool = False, requested: str | None = None) -> HardwareSnapshot:
    if refresh:
        clear_cache()
    selection = select(requested)
    return snapshot_for(selection)


def set_device_override(requested: str | None) -> Selection:
    return set_override(requested)


__all__ = [
    "CpuInfo",
    "DeploymentInfo",
    "DeviceInfo",
    "ExecutionPlan",
    "HardwareSnapshot",
    "IMPLEMENTED_KERNELS",
    "Issue",
    "PRECISIONS",
    "Selection",
    "SoftwareInfo",
    "build_capabilities",
    "clear_cache",
    "clear_override",
    "estimate_mlp_bytes",
    "get_override",
    "hardware_snapshot",
    "plan_execution",
    "probe_cpu_devices",
    "probe_cuda_devices",
    "probe_precision",
    "probe_software",
    "resolve",
    "select",
    "set_device_override",
    "snapshot_for",
    "triton_installed",
    "triton_version",
]
