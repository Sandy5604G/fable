"""Typed hardware information models.

Every value originates from a runtime probe or is explicitly ``None``/``unknown``.
No SKU table, memory capacity, architecture name or performance number is
invented here.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


@dataclass
class DeviceInfo:
    device_id: str
    device_type: str  # "cuda" | "cpu"
    status: str = "unknown"  # "available" | "unavailable" | "unknown"
    name: str | None = None
    vendor: str | None = None
    architecture: str | None = None
    compute_capability: str | None = None
    total_memory_bytes: int | None = None
    free_memory_bytes: int | None = None
    multiprocessor_count: int | None = None
    clock_rate_khz: int | None = None
    memory_clock_rate_khz: int | None = None
    memory_bus_width_bits: int | None = None
    l2_cache_bytes: int | None = None
    shared_memory_per_block: int | None = None
    shared_memory_per_block_optin: int | None = None
    registers_per_multiprocessor: int | None = None
    max_threads_per_block: int | None = None
    supported_precisions: list[str] = field(default_factory=list)
    triton_status: str = "unknown"  # "verified" | "installed_untested" | "unavailable" | "unknown"
    notes: list[str] = field(default_factory=list)

    def as_dict(self) -> dict:
        return {
            "device_id": self.device_id,
            "device_type": self.device_type,
            "status": self.status,
            "name": self.name,
            "vendor": self.vendor,
            "architecture": self.architecture,
            "compute_capability": self.compute_capability,
            "total_memory_bytes": self.total_memory_bytes,
            "free_memory_bytes": self.free_memory_bytes,
            "total_memory_gib": round(self.total_memory_bytes / 2**30, 2) if self.total_memory_bytes else None,
            "free_memory_gib": round(self.free_memory_bytes / 2**30, 2) if self.free_memory_bytes is not None else None,
            "multiprocessor_count": self.multiprocessor_count,
            "clock_rate_khz": self.clock_rate_khz,
            "memory_clock_rate_khz": self.memory_clock_rate_khz,
            "memory_bus_width_bits": self.memory_bus_width_bits,
            "l2_cache_bytes": self.l2_cache_bytes,
            "shared_memory_per_block": self.shared_memory_per_block,
            "shared_memory_per_block_optin": self.shared_memory_per_block_optin,
            "registers_per_multiprocessor": self.registers_per_multiprocessor,
            "max_threads_per_block": self.max_threads_per_block,
            "supported_precisions": list(self.supported_precisions),
            "triton_status": self.triton_status,
            "notes": list(self.notes),
        }


@dataclass
class CpuInfo:
    status: str = "unknown"
    name: str | None = None
    architecture: str | None = None
    physical_cores: int | None = None
    logical_cores: int | None = None
    total_memory_bytes: int | None = None
    available_memory_bytes: int | None = None
    supported_precisions: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    def as_dict(self) -> dict:
        return {
            "status": self.status,
            "name": self.name,
            "architecture": self.architecture,
            "physical_cores": self.physical_cores,
            "logical_cores": self.logical_cores,
            "total_memory_bytes": self.total_memory_bytes,
            "available_memory_bytes": self.available_memory_bytes,
            "total_memory_gib": round(self.total_memory_bytes / 2**30, 2) if self.total_memory_bytes else None,
            "available_memory_gib": (
                round(self.available_memory_bytes / 2**30, 2) if self.available_memory_bytes is not None else None
            ),
            "supported_precisions": list(self.supported_precisions),
            "notes": list(self.notes),
        }


@dataclass
class SoftwareInfo:
    os: str | None = None
    os_release: str | None = None
    machine: str | None = None
    python_version: str | None = None
    python_executable: str | None = None
    torch_version: str | None = None
    torch_cuda_build: str | None = None
    torch_hip_build: str | None = None
    triton_version: str | None = None
    triton_installed: bool = False
    driver_version: str | None = None
    cuda_available: bool = False
    cuda_device_count: int = 0
    notes: list[str] = field(default_factory=list)

    def as_dict(self) -> dict:
        return {
            "os": self.os,
            "os_release": self.os_release,
            "machine": self.machine,
            "python_version": self.python_version,
            "python_executable": self.python_executable,
            "torch_version": self.torch_version,
            "torch_cuda_build": self.torch_cuda_build,
            "torch_hip_build": self.torch_hip_build,
            "triton_version": self.triton_version,
            "triton_installed": self.triton_installed,
            "driver_version": self.driver_version,
            "cuda_available": self.cuda_available,
            "cuda_device_count": self.cuda_device_count,
            "notes": list(self.notes),
        }


@dataclass
class DeploymentInfo:
    mode: str = "server"  # "local" | "remote" | "container" | "server"
    execution_host: str = "backend"
    notes: list[str] = field(default_factory=list)

    def as_dict(self) -> dict:
        return {
            "mode": self.mode,
            "execution_host": self.execution_host,
            "notes": list(self.notes),
        }


@dataclass
class Issue:
    code: str
    severity: str  # "error" | "warning" | "info"
    message: str
    details: dict | None = None

    def as_dict(self) -> dict:
        return {"code": self.code, "severity": self.severity, "message": self.message, "details": self.details}


@dataclass
class Selection:
    requested: str
    selected_device: str
    reason: str
    fallback_used: bool = False
    candidates: list[str] = field(default_factory=list)

    def as_dict(self) -> dict:
        return {
            "requested": self.requested,
            "selected_device": self.selected_device,
            "reason": self.reason,
            "fallback_used": self.fallback_used,
            "candidates": list(self.candidates),
        }


@dataclass
class HardwareSnapshot:
    timestamp: str = field(default_factory=utc_now)
    selection: Selection = field(default_factory=lambda: Selection("auto", "cpu", "not probed"))
    devices: list[DeviceInfo] = field(default_factory=list)
    cpu: CpuInfo = field(default_factory=CpuInfo)
    software: SoftwareInfo = field(default_factory=SoftwareInfo)
    deployment: DeploymentInfo = field(default_factory=DeploymentInfo)
    capabilities: dict = field(default_factory=dict)
    issues: list[Issue] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    def selected(self) -> DeviceInfo | None:
        for device in self.devices:
            if device.device_id == self.selection.selected_device:
                return device
        return None

    def as_dict(self) -> dict:
        return {
            "schema": "fable.hardware/1",
            "timestamp": self.timestamp,
            "selection": self.selection.as_dict(),
            "selected_device": self.selected().as_dict() if self.selected() else None,
            "devices": [device.as_dict() for device in self.devices],
            "cpu": self.cpu.as_dict(),
            "software": self.software.as_dict(),
            "deployment": self.deployment.as_dict(),
            "capabilities": self.capabilities,
            "issues": [issue.as_dict() for issue in self.issues],
            "notes": list(self.notes),
        }


@dataclass
class ExecutionPlan:
    requested_device: str | None
    selected_device: str | None
    mode: str  # "triton_cuda" | "pytorch_cuda" | "cpu_reference" | "analysis_only" | "unsupported"
    backend: str | None
    available_strategies: list[str] = field(default_factory=list)
    feasible: bool = False
    fallback: str | None = None
    reasons: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    required_bytes: int | None = None
    free_bytes: int | None = None
    error: dict | None = None
    capabilities_used: dict = field(default_factory=dict)

    def as_dict(self) -> dict:
        return {
            "requested_device": self.requested_device,
            "selected_device": self.selected_device,
            "mode": self.mode,
            "backend": self.backend,
            "available_strategies": list(self.available_strategies),
            "feasible": self.feasible,
            "fallback": self.fallback,
            "reasons": list(self.reasons),
            "warnings": list(self.warnings),
            "required_bytes": self.required_bytes,
            "free_bytes": self.free_bytes,
            "error": self.error,
            "capabilities_used": self.capabilities_used,
        }
