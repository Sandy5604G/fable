"""Runtime hardware detection.

Nothing in this module assumes a GPU vendor, SKU, memory size, CUDA version or
core count. Probes are wrapped defensively: an unavailable metric stays ``None``
and a note explains why, instead of substituting a plausible-looking value.
"""

from __future__ import annotations

import os
import platform
import shutil
import subprocess
import sys
import time
from functools import lru_cache

from fable.hardware.models import CpuInfo, DeviceInfo, SoftwareInfo, utc_now

_PRECISION_TORCH = {
    "float32": "float32",
    "float16": "float16",
    "bfloat16": "bfloat16",
}


def _torch():
    import torch

    return torch


@lru_cache(maxsize=32)
def probe_precision(device_id: str, precision: str) -> bool:
    """Execute a tiny op in the requested precision to see if the device supports it."""
    try:
        torch = _torch()
        dtype = getattr(torch, _PRECISION_TORCH[precision])
        left = torch.ones((2, 2), device=device_id, dtype=dtype)
        out = left @ left
        if str(device_id).startswith("cuda"):
            torch.cuda.synchronize()
        elif precision in {"float16", "bfloat16"} and not bool(torch.isfinite(out).all()):
            return False
        return bool(torch.isfinite(out).all())
    except Exception:
        return False


@lru_cache(maxsize=1)
def triton_installed() -> bool:
    try:
        import triton  # noqa: F401

        return True
    except Exception:
        return False


@lru_cache(maxsize=1)
def triton_version() -> str | None:
    try:
        import triton

        return getattr(triton, "__version__", "unknown")
    except Exception:
        return None


@lru_cache(maxsize=1)
def driver_version() -> str | None:
    try:
        import pynvml

        pynvml.nvmlInit()
        raw = pynvml.nvmlSystemGetDriverVersion()
        return raw.decode() if isinstance(raw, bytes) else str(raw)
    except Exception:
        pass
    exe = shutil.which("nvidia-smi")
    if not exe:
        return None
    try:
        out = subprocess.run(
            [exe, "--query-gpu=driver_version", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=8,
            check=False,
        )
        line = out.stdout.strip().splitlines()
        return line[0].strip() if line else None
    except Exception:
        return None


def _vendor_from_runtime() -> str | None:
    """Vendor inferred from the installed torch accelerator build, not GPU names."""
    try:
        torch = _torch()
    except Exception:
        return None
    if getattr(torch.version, "hip", None):
        return "AMD"
    if getattr(torch.version, "cuda", None):
        return "NVIDIA"
    if getattr(torch, "xpu", None) and torch.xpu.is_available():
        return "Intel"
    return None


def _triton_status_for(device_type: str) -> str:
    if not triton_installed():
        return "unavailable"
    if device_type != "cuda":
        return "unavailable"
    try:
        from fable.kernels.triton_ops import last_compiled_metadata

        for name in ("fused_mlp", "matmul", "softmax", "layernorm", "activation", "gated_elementwise"):
            if last_compiled_metadata(name):
                return "verified"
    except Exception:
        pass
    return "installed_untested"


def probe_cuda_devices() -> list[DeviceInfo]:
    try:
        torch = _torch()
    except Exception:
        return []
    devices: list[DeviceInfo] = []
    try:
        if not torch.cuda.is_available():
            return devices
        count = torch.cuda.device_count()
    except Exception:
        return devices

    vendor = _vendor_from_runtime()
    for index in range(count):
        device_id = f"cuda:{index}"
        info = DeviceInfo(device_id=device_id, device_type="cuda", status="available", vendor=vendor)
        try:
            props = torch.cuda.get_device_properties(index)
            info.name = torch.cuda.get_device_name(index)
            info.total_memory_bytes = int(getattr(props, "total_memory", 0)) or None
            major = getattr(props, "major", None)
            minor = getattr(props, "minor", None)
            if major is not None and minor is not None:
                info.compute_capability = f"{major}.{minor}"
            info.multiprocessor_count = getattr(props, "multi_processor_count", None)
            info.clock_rate_khz = getattr(props, "clock_rate", None) or None
            info.memory_clock_rate_khz = getattr(props, "memory_clock_rate", None) or None
            info.memory_bus_width_bits = getattr(props, "memory_bus_width", None) or None
            info.l2_cache_bytes = getattr(props, "L2_cache_size", None) or None
            info.shared_memory_per_block = getattr(props, "shared_memory_per_block", None)
            info.shared_memory_per_block_optin = getattr(props, "shared_memory_per_block_optin", None)
            info.registers_per_multiprocessor = getattr(props, "regs_per_multiprocessor", None)
            info.max_threads_per_block = getattr(props, "max_threads_per_multi_processor", None)
        except Exception as exc:
            info.status = "unknown"
            info.notes.append(f"Device properties could not be read: {exc}")
        try:
            free, total = torch.cuda.mem_get_info(index)
            info.free_memory_bytes = int(free)
            info.total_memory_bytes = info.total_memory_bytes or int(total)
        except Exception as exc:
            info.notes.append(f"Free memory could not be queried: {exc}")
        info.supported_precisions = [p for p in _PRECISION_TORCH if probe_precision(device_id, p)]
        info.triton_status = _triton_status_for("cuda")
        info.notes.append(
            "Architecture name is not exposed by PyTorch; compute capability is reported instead."
        )
        devices.append(info)
    return devices


def probe_cpu_devices() -> CpuInfo:
    info = CpuInfo(status="available")
    info.name = platform.processor() or None
    info.architecture = platform.machine() or None
    info.logical_cores = os.cpu_count()
    try:
        import psutil

        info.physical_cores = psutil.cpu_count(logical=False)
        memory = psutil.virtual_memory()
        info.total_memory_bytes = int(memory.total)
        info.available_memory_bytes = int(memory.available)
    except Exception as exc:
        info.notes.append(f"psutil is unavailable; physical cores and system memory stay unknown ({exc}).")
    info.supported_precisions = [p for p in _PRECISION_TORCH if probe_precision("cpu", p)]
    if not info.name:
        info.notes.append("CPU model name is not exposed by platform.processor() on this OS.")
    return info


def probe_software() -> SoftwareInfo:
    try:
        torch = _torch()
        torch_version = torch.__version__
        cuda_build = getattr(torch.version, "cuda", None)
        hip_build = getattr(torch.version, "hip", None)
        try:
            cuda_available = bool(torch.cuda.is_available())
            device_count = torch.cuda.device_count() if cuda_available else 0
        except Exception:
            cuda_available = False
            device_count = 0
    except Exception as exc:
        return SoftwareInfo(notes=[f"PyTorch could not be imported: {exc}"])
    return SoftwareInfo(
        os=platform.system() or None,
        os_release=platform.release() or None,
        machine=platform.machine() or None,
        python_version=platform.python_version(),
        python_executable=sys.executable,
        torch_version=torch_version,
        torch_cuda_build=cuda_build,
        torch_hip_build=hip_build,
        triton_version=triton_version(),
        triton_installed=triton_installed(),
        driver_version=driver_version(),
        cuda_available=cuda_available,
        cuda_device_count=device_count,
    )


def _deployment_info() -> dict:
    explicit = (os.environ.get("FABLE_DEPLOYMENT") or "").strip().lower()
    container = os.path.exists("/.dockerenv") or os.environ.get("KUBERNETES_SERVICE_HOST") is not None
    if explicit in {"local", "remote", "container", "server"}:
        mode = explicit
    elif container:
        mode = "container"
    else:
        mode = "server"
    notes = [
        "Hardware shown by FABLE describes the backend execution machine, not the browser client.",
    ]
    if mode == "server":
        notes.append("Set FABLE_DEPLOYMENT=local|remote|container to label the deployment explicitly.")
    return {"mode": mode, "execution_host": "backend", "notes": notes}


_STATIC_CACHE: dict = {"at": 0.0, "devices": None, "cpu": None, "software": None}
_STATIC_TTL_S = 2.0


def _static_parts() -> tuple[list[DeviceInfo], CpuInfo, SoftwareInfo]:
    now = time.monotonic()
    if _STATIC_CACHE["devices"] is not None and now - _STATIC_CACHE["at"] < _STATIC_TTL_S:
        return _STATIC_CACHE["devices"], _STATIC_CACHE["cpu"], _STATIC_CACHE["software"]
    devices = probe_cuda_devices()
    cpu = probe_cpu_devices()
    software = probe_software()
    _STATIC_CACHE.update(at=now, devices=devices, cpu=cpu, software=software)
    return devices, cpu, software


def refresh_free_memory(devices: list[DeviceInfo]) -> None:
    try:
        torch = _torch()
    except Exception:
        return
    for device in devices:
        if device.device_type != "cuda" or device.status != "available":
            continue
        try:
            free, total = torch.cuda.mem_get_info(int(device.device_id.split(":")[1]))
            device.free_memory_bytes = int(free)
            device.total_memory_bytes = device.total_memory_bytes or int(total)
        except Exception:
            pass


def static_snapshot() -> tuple[list[DeviceInfo], CpuInfo, SoftwareInfo, dict]:
    devices, cpu, software = _static_parts()
    # Copy so callers cannot mutate the cached detection results.
    import copy

    devices = copy.deepcopy(devices)
    refresh_free_memory(devices)
    return devices, copy.deepcopy(cpu), copy.deepcopy(software), _deployment_info()


def clear_cache() -> None:
    _STATIC_CACHE.update(at=0.0, devices=None, cpu=None, software=None)
    probe_precision.cache_clear()
    triton_installed.cache_clear()
    triton_version.cache_clear()
    driver_version.cache_clear()


def timestamp() -> str:
    return utc_now()
