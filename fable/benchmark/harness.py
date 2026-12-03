"""Timing and benchmarking primitives.

CUDA events are used on GPU (accurate kernel timing including asynchronous
workflows); ``perf_counter`` is used on CPU and is labelled as such. Every result
records the device and software versions that produced it.
"""

from __future__ import annotations

import math
import statistics
import time
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Callable

import torch

from fable.core.device import get_gpu_info, triton_version
from fable.core.identity import hardware_fingerprint, installation_identity


@lru_cache(maxsize=1)
def _package_version() -> str | None:
    try:
        from fable import __version__

        return __version__
    except Exception:
        return None


@lru_cache(maxsize=1)
def environment_snapshot() -> dict:
    """Version, hardware and installation identity recorded with every benchmark.

    The snapshot is flat so stored experiments remain comparable. Keys added
    after revision 1 are additive; ``revision`` records which set is present.
    Memory figures here are capacities, not live usage. The hardware fingerprint
    covers hardware attributes only, so it is identical across installations on
    one machine and differs between machines.
    """
    gpu = get_gpu_info()
    try:
        from fable.hardware import hardware_snapshot

        snapshot = hardware_snapshot()
        software = snapshot.software
        cpu = snapshot.cpu
        deployment = snapshot.deployment
    except Exception:  # never let reporting metadata break a benchmark
        snapshot = software = cpu = deployment = None
    environment = {
        "schema": "fable.benchmark.environment/1",
        "revision": 3,
        "fable_version": _package_version(),
        "torch_version": torch.__version__,
        "torch_cuda_build": torch.version.cuda,
        "torch_hip_build": getattr(torch.version, "hip", None),
        "triton_version": triton_version(),
        "gpu_name": gpu.name,
        "gpu_device_id": gpu.device_id,
        "gpu_vendor": gpu.vendor,
        "gpu_architecture": gpu.architecture,
        "gpu_multiprocessor_count": gpu.multiprocessor_count,
        "gpu_l2_cache_bytes": gpu.l2_cache_bytes,
        "gpu_total_memory_bytes": gpu.total_memory_bytes,
        "gpu_free_memory_bytes": gpu.free_memory_bytes,
        "compute_capability": gpu.compute_capability,
        "driver_version": gpu.driver_version,
        "cuda_available": gpu.available,
        "cuda_device_count": getattr(software, "cuda_device_count", None),
        "cpu_name": getattr(cpu, "name", None),
        "cpu_logical_cores": getattr(cpu, "logical_cores", None),
        "cpu_total_memory_bytes": getattr(cpu, "total_memory_bytes", None),
        "os": getattr(software, "os", None),
        "os_release": getattr(software, "os_release", None),
        "python_version": getattr(software, "python_version", None),
        "deployment_mode": getattr(deployment, "mode", None),
        "execution_host": getattr(deployment, "execution_host", "backend"),
    }
    try:
        identity = installation_identity()
    except Exception as exc:  # identity problems must not break a measurement
        identity = {"installation_id": None, "error": f"{type(exc).__name__}: {exc}"}
    environment["installation_id"] = identity.get("installation_id")
    environment["installation_id_source"] = identity.get("source")
    environment["installation_created_at"] = identity.get("created_at")
    if identity.get("error"):
        environment["installation_error"] = identity["error"]
    fingerprint = hardware_fingerprint(environment)
    environment["hardware_fingerprint"] = fingerprint["hash"]
    environment["hardware_fingerprint_inputs"] = fingerprint["inputs"]
    return environment


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return math.nan
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    rank = (len(ordered) - 1) * (pct / 100.0)
    low = math.floor(rank)
    high = math.ceil(rank)
    if low == high:
        return ordered[int(rank)]
    weight = rank - low
    return ordered[low] * (1 - weight) + ordered[high] * weight


def summarize_ms(samples_ms: list[float]) -> dict:
    if not samples_ms:
        return {}
    return {
        "count": len(samples_ms),
        "median_ms": statistics.median(samples_ms),
        "mean_ms": statistics.fmean(samples_ms),
        "min_ms": min(samples_ms),
        "max_ms": max(samples_ms),
        "p10_ms": _percentile(samples_ms, 10),
        "p90_ms": _percentile(samples_ms, 90),
        "p95_ms": _percentile(samples_ms, 95),
        "stdev_ms": statistics.stdev(samples_ms) if len(samples_ms) > 1 else 0.0,
        "samples_ms": samples_ms,
    }


@dataclass
class BenchmarkResult:
    label: str
    device: str
    stats: dict
    warmup: int
    reps: int
    tokens: int | None = None
    peak_memory_bytes: int | None = None
    memory_delta_bytes: int | None = None
    compile_time_ms: float | None = None
    first_call_ms: float | None = None
    backend: str | None = None
    dims: dict | None = None
    dtype: str | None = None
    config: dict | None = None
    notes: list[str] = field(default_factory=list)

    @property
    def median_ms(self) -> float:
        return self.stats.get("median_ms", math.nan)

    @property
    def tokens_per_second(self) -> float | None:
        if not self.tokens:
            return None
        seconds = self.median_ms / 1000.0
        return self.tokens / seconds if seconds > 0 else None

    def as_dict(self, include_samples: bool = True) -> dict:
        stats = dict(self.stats)
        if not include_samples:
            stats.pop("samples_ms", None)
        return {
            "label": self.label,
            "device": self.device,
            "execution_mode": "cuda" if self.device.startswith("cuda") else "cpu",
            "backend": self.backend,
            "dims": self.dims,
            "dtype": self.dtype,
            "config": self.config,
            "warmup": self.warmup,
            "reps": self.reps,
            "tokens": self.tokens,
            "tokens_per_second": self.tokens_per_second,
            "stats": stats,
            "peak_memory_bytes": self.peak_memory_bytes,
            "memory_delta_bytes": self.memory_delta_bytes,
            "compile_time_ms": self.compile_time_ms,
            "first_call_ms": self.first_call_ms,
            "notes": self.notes,
            "environment": environment_snapshot(),
        }


def measure(
    fn: Callable[[], object],
    *,
    label: str = "fn",
    device: str = "cpu",
    warmup: int = 10,
    reps: int = 50,
    tokens: int | None = None,
    compile_time_ms: float | None = None,
    first_call_ms: float | None = None,
    backend: str | None = None,
    dims: dict | None = None,
    dtype: str | None = None,
    config: dict | None = None,
) -> BenchmarkResult:
    """Time ``fn`` with warm-up. The same harness is used for every baseline."""
    if reps < 1:
        raise ValueError("reps must be >= 1")
    is_cuda = str(device).startswith("cuda") and torch.cuda.is_available()
    notes: list[str] = []
    if str(device).startswith("cuda") and not is_cuda:
        raise RuntimeError("CUDA benchmarking requested but CUDA is unavailable")

    memory_delta = None
    peak_memory = None
    if is_cuda:
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        before = torch.cuda.memory_allocated()

    # Warm-up is applied to every implementation, never only to the optimized one.
    for _ in range(max(0, warmup)):
        fn()
    if is_cuda:
        torch.cuda.synchronize()

    samples: list[float] = []
    if is_cuda:
        try:
            events = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)) for _ in range(reps)]
            for start_event, end_event in events:
                start_event.record()
                fn()
                end_event.record()
            torch.cuda.synchronize()
            samples = [start_event.elapsed_time(end_event) for start_event, end_event in events]
            if any(sample <= 0 for sample in samples):
                raise RuntimeError("CUDA event timing returned a non-positive interval")
        except Exception as exc:
            notes.append(f"CUDA event timing failed ({exc}); fell back to wall-clock measurement.")
            samples = _wall_clock(fn, reps)
            torch.cuda.synchronize()
        peak_memory = torch.cuda.max_memory_allocated()
        memory_delta = peak_memory - before
    else:
        samples = _wall_clock(fn, reps)
        notes.append("CPU execution timed with time.perf_counter; no GPU timing is implied.")

    stats = summarize_ms(samples)
    return BenchmarkResult(
        label=label,
        device=device,
        stats=stats,
        warmup=warmup,
        reps=reps,
        tokens=tokens,
        peak_memory_bytes=peak_memory,
        memory_delta_bytes=memory_delta,
        compile_time_ms=compile_time_ms,
        first_call_ms=first_call_ms,
        backend=backend,
        dims=dims,
        dtype=dtype,
        config=config,
        notes=notes,
    )


def _wall_clock(fn: Callable[[], object], reps: int) -> list[float]:
    samples = []
    for _ in range(reps):
        start = time.perf_counter_ns()
        fn()
        samples.append((time.perf_counter_ns() - start) / 1e6)
    return samples


def compare(baseline: BenchmarkResult, optimized: BenchmarkResult) -> dict:
    base = baseline.median_ms
    opt = optimized.median_ms
    speedup = base / opt if opt and opt > 0 else None
    return {
        "baseline_label": baseline.label,
        "optimized_label": optimized.label,
        "baseline_median_ms": base,
        "optimized_median_ms": opt,
        "speedup": speedup,
        "latency_reduction_pct": ((base - opt) / base * 100.0) if base and base > 0 and speedup is not None else None,
        "baseline_tokens_per_second": baseline.tokens_per_second,
        "optimized_tokens_per_second": optimized.tokens_per_second,
        "baseline_p95_ms": baseline.stats.get("p95_ms"),
        "optimized_p95_ms": optimized.stats.get("p95_ms"),
        "device": optimized.device,
        "execution_mode": "cuda" if optimized.device.startswith("cuda") else "cpu",
        "peak_memory_bytes": optimized.peak_memory_bytes,
        "memory_delta_bytes": optimized.memory_delta_bytes,
        "compile_time_ms": optimized.compile_time_ms,
        "environment": environment_snapshot(),
    }
