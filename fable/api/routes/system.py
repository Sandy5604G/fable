"""System, capability and live-monitoring routes."""

from __future__ import annotations

import platform
import time
from datetime import datetime, timezone

import torch
from fastapi import APIRouter

import fable
from fable.benchmark.harness import environment_snapshot
from fable.config import settings
from fable.core.device import get_gpu_info, hardware_report, nvidia_smi_info
from fable.kernels.triton_ops import TRITON_AVAILABLE, last_compiled_metadata
from fable.optimizer import cache as autotune_cache
from fable.store import count_experiments, db_path

router = APIRouter(prefix="/api", tags=["system"])
_STARTED = time.time()


@router.get("/health")
def health() -> dict:
    from fable.hardware import hardware_snapshot

    gpu = get_gpu_info()
    snapshot = hardware_snapshot()
    backends = snapshot.capabilities.get("backends", {})
    if backends.get("triton_cuda", {}).get("status") == "available":
        execution_mode = "triton_cuda"
    elif backends.get("pytorch_cuda", {}).get("status") == "available":
        execution_mode = "pytorch_cuda"
    else:
        execution_mode = "cpu_reference"
    return {
        "status": "ok",
        "fable_version": fable.__version__,
        "uptime_s": round(time.time() - _STARTED, 1),
        "cuda_available": torch.cuda.is_available(),
        "triton_available": TRITON_AVAILABLE,
        "gpu_available": gpu.available,
        "gpu_name": gpu.name,
        "device": settings.device,
        "selected_device": snapshot.selection.selected_device,
        "execution_mode": execution_mode,
        "execution_host": snapshot.deployment.execution_host,
        "deployment_mode": snapshot.deployment.mode,
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }


@router.get("/system/gpu")
def gpu_info() -> dict:
    return get_gpu_info().as_dict()


@router.get("/system/config")
def system_config() -> dict:
    return settings.as_dict()


@router.get("/system/hardware")
def system_hardware() -> dict:
    return hardware_report()


@router.get("/system/environment")
def system_environment() -> dict:
    return environment_snapshot()


@router.get("/system/monitor")
def system_monitor() -> dict:
    """Live GPU metrics. Unknown values stay ``None`` rather than being invented."""
    gpu = get_gpu_info()
    live = nvidia_smi_info() if gpu.available else None
    memory = None
    if gpu.available:
        try:
            free, total = torch.cuda.mem_get_info(gpu.device_index)
            memory = {
                "free_bytes": int(free),
                "total_bytes": int(total),
                "used_bytes": int(total - free),
                "torch_reserved_bytes": int(torch.cuda.memory_reserved()),
                "torch_allocated_bytes": int(torch.cuda.memory_allocated()),
            }
        except Exception:
            memory = None
    return {
        "available": gpu.available,
        "gpu": gpu.as_dict(),
        "live": live,
        "memory": memory,
        "triton_compiled_kernels": last_compiled_metadata("fused_mlp"),
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }


@router.get("/system/process")
def process_info() -> dict:
    try:
        import psutil

        process = psutil.Process()
        return {
            "rss_bytes": process.memory_info().rss,
            "cpu_percent": process.cpu_percent(interval=None),
            "threads": process.num_threads(),
            "python": platform.python_version(),
        }
    except Exception as exc:
        return {"available": False, "reason": str(exc)}


@router.get("/capabilities")
def capabilities() -> dict:
    from fable.compiler.patterns import transformer_support
    from fable.hardware import hardware_snapshot

    snapshot = hardware_snapshot()
    backends = snapshot.capabilities.get("backends", {})
    triton_status = backends.get("triton_cuda", {}).get("status", "unavailable")
    return {
        "fable_version": fable.__version__,
        "execution": {
            "cpu_pytorch_reference": "available",
            "triton_cuda_kernels": triton_status,
            "full_graph_fusion": "available" if triton_status == "available" else "requires_cuda_triton",
            "partial_graph_execution": "not_implemented",
            "arbitrary_user_code_execution": "not_implemented_and_intentional",
        },
        "patterns": transformer_support(),
        "integrations": {
            "huggingface_transformers": "supported (Qwen2.5-0.5B-Instruct reference path)",
            "vllm_adapter": "experimental_and_unverified",
            "vllm_note": "FABLE does not ship vLLM by default. The adapter only reports success when vLLM "
            "actually accepts the deployed artifacts; otherwise it reports the exact failure.",
        },
        "storage": {
            "experiments": count_experiments(),
            "database": str(db_path()),
            "autotune_cache_entries": len(autotune_cache.all_entries()),
        },
    }
