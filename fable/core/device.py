"""Backward-compatible device facade over :mod:`fable.hardware`.

This module used to own hardware probing. Probing now lives in the Hardware
Intelligence Service (``fable.hardware``), which models CPU, every visible CUDA
device, software versions, deployment mode and capabilities. The functions here
keep the historical import paths alive for callers and reports.

No value is hardcoded: everything is probed at runtime and unknown metrics stay
``None`` with an explanatory note.
"""

from __future__ import annotations

import platform
import shutil
import subprocess
import sys
from dataclasses import dataclass, field

from fable.config import settings
from fable.hardware import detector as _detector
from fable.hardware import selector as _selector
from fable.hardware.models import DeviceInfo


def _torch():
    import torch

    return torch


def resolve_device(requested: str | None = None) -> str:
    """Resolve ``auto``/``cuda``/``cuda:N``/``cpu`` to an existing device string.

    An explicit request that cannot be satisfied raises
    :class:`fable.core.errors.BackendUnavailableError` instead of being silently
    rewritten to CPU.
    """
    return _selector.resolve(requested)


def device_type(device: str) -> str:
    return "cuda" if str(device).startswith("cuda") else "cpu"


def is_cuda_available() -> bool:
    try:
        return bool(_torch().cuda.is_available())
    except Exception:
        return False


def triton_available() -> bool:
    return _detector.triton_installed()


def triton_version() -> str | None:
    return _detector.triton_version()


def driver_version() -> str | None:
    return _detector.driver_version()


def nvidia_smi_info() -> dict | None:
    """NVML-style live metrics via ``nvidia-smi``.

    Deliberately NVIDIA-only; on other vendors this returns ``None`` and callers
    must treat live telemetry as unknown rather than guessing.
    """
    exe = shutil.which("nvidia-smi")
    if not exe:
        return None
    try:
        out = subprocess.run(
            [
                exe,
                "--query-gpu=name,memory.total,memory.used,memory.free,"
                "temperature.gpu,utilization.gpu,power.draw,driver_version",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=8,
            check=False,
        )
        if out.returncode != 0 or not out.stdout.strip():
            return None
        parts = [p.strip() for p in out.stdout.strip().splitlines()[0].split(",")]
        keys = [
            "name",
            "memory_total_mib",
            "memory_used_mib",
            "memory_free_mib",
            "temperature_c",
            "utilization_pct",
            "power_w",
            "driver_version",
        ]
        info = {}
        for key, value in zip(keys, parts):
            try:
                info[key] = float(value) if key not in {"name", "driver_version"} else value
            except ValueError:
                info[key] = None
        return info
    except Exception:
        return None


@dataclass
class GpuInfo:
    """Flattened view of one CUDA device, kept for legacy callers."""

    available: bool
    name: str | None = None
    device_index: int = 0
    device_id: str | None = None
    status: str = "unavailable"
    vendor: str | None = None
    architecture: str | None = None
    total_memory_bytes: int | None = None
    free_memory_bytes: int | None = None
    compute_capability: str | None = None
    multiprocessor_count: int | None = None
    clock_rate_khz: int | None = None
    memory_clock_rate_khz: int | None = None
    memory_bus_width_bits: int | None = None
    l2_cache_bytes: int | None = None
    shared_memory_per_block: int | None = None
    shared_memory_per_block_optin: int | None = None
    registers_per_block: int | None = None
    max_threads_per_block: int | None = None
    cuda_version: str | None = None
    driver_version: str | None = None
    bf16_supported: bool | None = None
    supported_precisions: list[str] = field(default_factory=list)
    triton_status: str = "unknown"
    multi_gpu: bool = False
    notes: list[str] = field(default_factory=list)

    def as_dict(self) -> dict:
        return {
            "available": self.available,
            "status": self.status,
            "name": self.name,
            "device_index": self.device_index,
            "device_id": self.device_id,
            "vendor": self.vendor,
            "architecture": self.architecture,
            "total_memory_bytes": self.total_memory_bytes,
            "total_memory_gib": round(self.total_memory_bytes / 2**30, 2) if self.total_memory_bytes else None,
            "free_memory_bytes": self.free_memory_bytes,
            "free_memory_gib": round(self.free_memory_bytes / 2**30, 2) if self.free_memory_bytes is not None else None,
            "compute_capability": self.compute_capability,
            "multiprocessor_count": self.multiprocessor_count,
            "clock_rate_khz": self.clock_rate_khz,
            "memory_clock_rate_khz": self.memory_clock_rate_khz,
            "memory_bus_width_bits": self.memory_bus_width_bits,
            "l2_cache_bytes": self.l2_cache_bytes,
            "shared_memory_per_block": self.shared_memory_per_block,
            "shared_memory_per_block_optin": self.shared_memory_per_block_optin,
            "registers_per_block": self.registers_per_block,
            "max_threads_per_block": self.max_threads_per_block,
            "cuda_version": self.cuda_version,
            "driver_version": self.driver_version,
            "bf16_supported": self.bf16_supported,
            "supported_precisions": list(self.supported_precisions),
            "triton_status": self.triton_status,
            "multi_gpu": self.multi_gpu,
            "notes": list(self.notes),
        }


def _from_device(device: DeviceInfo, software) -> GpuInfo:
    precisions = list(device.supported_precisions)
    return GpuInfo(
        available=device.status == "available",
        status=device.status,
        name=device.name,
        device_index=int(device.device_id.split(":")[1]) if ":" in device.device_id else 0,
        device_id=device.device_id,
        vendor=device.vendor,
        architecture=device.architecture,
        total_memory_bytes=device.total_memory_bytes,
        free_memory_bytes=device.free_memory_bytes,
        compute_capability=device.compute_capability,
        multiprocessor_count=device.multiprocessor_count,
        clock_rate_khz=device.clock_rate_khz,
        memory_clock_rate_khz=device.memory_clock_rate_khz,
        memory_bus_width_bits=device.memory_bus_width_bits,
        l2_cache_bytes=device.l2_cache_bytes,
        shared_memory_per_block=device.shared_memory_per_block,
        shared_memory_per_block_optin=device.shared_memory_per_block_optin,
        registers_per_block=device.registers_per_multiprocessor,
        max_threads_per_block=device.max_threads_per_block,
        cuda_version=software.torch_cuda_build,
        driver_version=software.driver_version,
        bf16_supported=("bfloat16" in precisions) if precisions else None,
        supported_precisions=precisions,
        triton_status=device.triton_status,
        multi_gpu=software.cuda_device_count > 1,
        notes=list(device.notes),
    )


def get_gpu_info(device_index: int | None = None) -> GpuInfo:
    """Return information for an explicit CUDA index or the currently selected device.

    ``available`` is only true when a real CUDA device was probed at that index.
    When no index is given and the selected device is CPU, an unavailable entry is
    returned with a note explaining that CPU is selected.
    """
    if device_index is None:
        selected = _selector.resolve(None)
        if not str(selected).startswith("cuda"):
            return GpuInfo(
                available=False,
                status="unavailable",
                device_id="cpu",
                notes=["The selected execution device is CPU; no CUDA device is active for FABLE."],
            )
        index = int(str(selected).split(":")[1])
    else:
        index = int(device_index)

    devices = _detector.probe_cuda_devices()
    for device in devices:
        if device.device_id == f"cuda:{index}":
            return _from_device(device, _detector.probe_software())
    return GpuInfo(
        available=False,
        status="unavailable",
        device_index=index,
        device_id=f"cuda:{index}",
        notes=[f"cuda:{index} was not reported by the runtime GPU probe."],
    )


def hardware_report() -> dict:
    """Full environment/compatibility report surfaced by CLI and API.

    Legacy top-level keys are preserved; the typed snapshot is embedded under
    ``hardware`` so new clients can consume the richer schema.
    """
    from fable.hardware import hardware_snapshot

    snapshot = hardware_snapshot()
    software = snapshot.software
    cpu = snapshot.cpu
    gpu = get_gpu_info()
    return {
        "schema": "fable.hardware/1",
        "timestamp": snapshot.timestamp,
        "platform": {
            "os": software.os or platform.system(),
            "release": software.os_release or platform.release(),
            "machine": software.machine or platform.machine(),
            "python": software.python_version or platform.python_version(),
            "processor": cpu.name or platform.processor() or None,
        },
        "python_executable": software.python_executable or sys.executable,
        "torch_version": software.torch_version,
        "torch_cuda_build": software.torch_cuda_build,
        "torch_hip_build": software.torch_hip_build,
        "cuda_available": software.cuda_available,
        "triton_available": software.triton_installed,
        "triton_version": software.triton_version,
        "gpu": gpu.as_dict(),
        "cuda_device_count": software.cuda_device_count,
        "issues": [issue.as_dict() for issue in snapshot.issues],
        "selection": snapshot.selection.as_dict(),
        "deployment": snapshot.deployment.as_dict(),
        "capabilities": snapshot.capabilities,
        "hardware": snapshot.as_dict(),
    }


def selected_device() -> str:
    return _selector.resolve(None)


def device_settings() -> dict:
    return {
        "configured": settings.device,
        "selected": selected_device(),
        "memory_safety_fraction": settings.memory_safety_fraction,
        "allow_cpu_fallback": settings.allow_cpu_fallback,
        "deployment": settings.deployment,
    }
