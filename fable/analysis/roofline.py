"""Roofline analysis.

Peak compute and bandwidth are derived from device properties when available.
When a value cannot be obtained (for example memory bus width on some Windows
drivers) the roofline is reported as incomplete instead of being filled with a
hardcoded SKU number.
"""

from __future__ import annotations

from dataclasses import dataclass

from fable.core.device import get_gpu_info


def peak_compute_tflops(dtype: str = "float32") -> dict:
    gpu = get_gpu_info()
    if not gpu.available or not gpu.multiprocessor_count or not gpu.clock_rate_khz:
        return {"value": None, "source": "unavailable", "note": "SM count or clock rate unavailable."}
    if gpu.vendor != "NVIDIA":
        return {
            "value": None,
            "source": "not_modelled",
            "note": (
                f"Vendor is {gpu.vendor or 'unknown'}; FABLE does not model peak compute for this "
                "vendor's SM layout."
            ),
        }
    if dtype != "float32":
        return {
            "value_tflops": None,
            "dtype": dtype,
            "source": "not_modelled",
            "note": (
                "Tensor-core peak depends on the exact architecture and is not measured here. "
                "FABLE refuses to publish a modelled tensor-core number."
            ),
            "measured": False,
        }

    clock_hz = gpu.clock_rate_khz * 1_000.0
    # Analytical upper bound only; the per-SM lane count is an explicit model
    # assumption, not a measured roofline.
    fp32_flops = gpu.multiprocessor_count * clock_hz * 128 * 2
    value = fp32_flops / 1e12
    return {
        "value_tflops": value,
        "dtype": dtype,
        "source": "analytical model from SM count and clock rate",
        "assumptions": [
            "128 FP32 lanes per SM",
            "2 FLOP per FMA",
            "This is an analytical upper bound, not a measured peak.",
        ],
        "measured": False,
    }


def peak_bandwidth_gbps() -> dict:
    gpu = get_gpu_info()
    if gpu.memory_clock_rate_khz and gpu.memory_bus_width_bits:
        # GDDR: 2 transfers per clock.
        gbps = gpu.memory_clock_rate_khz * 1_000.0 * 2 * (gpu.memory_bus_width_bits / 8) / 1e9
        return {"value_gbps": gbps, "source": "device properties", "measured": False}
    return {
        "value_gbps": None,
        "source": "unavailable",
        "note": (
            "Memory clock rate and bus width are not exposed by torch on this platform. "
            "FABLE reports the roofline bandwidth as unknown rather than guessing a value."
        ),
    }


def arithmetic_intensity(flops: float, bytes_moved: float) -> float | None:
    if not bytes_moved:
        return None
    return flops / bytes_moved


@dataclass
class RooflinePoint:
    label: str
    flops: float
    bytes_moved: float
    latency_ms: float | None = None
    peak_tflops: float | None = None
    peak_gbps: float | None = None

    def as_dict(self) -> dict:
        intensity = arithmetic_intensity(self.flops, self.bytes_moved)
        attainable = None
        bound = "unknown"
        if intensity is not None:
            compute_limit = self.peak_tflops
            bandwidth_limit = (intensity * self.peak_gbps / 1000.0) if self.peak_gbps else None
            candidates = [v for v in (compute_limit, bandwidth_limit) if v]
            attainable = min(candidates) if candidates else None
            if compute_limit and bandwidth_limit:
                bound = "compute" if compute_limit < bandwidth_limit else "memory"
            elif compute_limit:
                bound = "compute (bandwidth unknown)"
            elif bandwidth_limit:
                bound = "memory (compute peak unknown)"
        achieved = None
        if self.latency_ms and self.latency_ms > 0:
            achieved = self.flops / (self.latency_ms / 1000.0) / 1e12
        utilization = (achieved / attainable * 100.0) if achieved and attainable else None
        return {
            "label": self.label,
            "flops": self.flops,
            "bytes_moved": self.bytes_moved,
            "arithmetic_intensity": intensity,
            "bound": bound,
            "attainable_tflops": attainable,
            "achieved_tflops": achieved,
            "roofline_utilisation_pct": utilization,
            "latency_ms": self.latency_ms,
            "peak_tflops_used": self.peak_tflops,
            "peak_bandwidth_used_gbps": self.peak_gbps,
        }


def analyze_workload(
    *,
    m: int,
    k: int | None,
    n: int | None,
    h: int | None = None,
    dtype: str = "float32",
    gated: bool = False,
    latency_ms: float | None = None,
    label: str = "workload",
) -> dict:
    """Analytical FLOPs and bytes for an MLP-shaped workload plus roofline point."""
    compute = peak_compute_tflops(dtype)
    bandwidth = peak_bandwidth_gbps()
    peak_t = compute.get("value_tflops")
    peak_bw = bandwidth.get("value_gbps")

    flops = 0.0
    bytes_unfused = 0.0
    if k and h and n:
        bpp = 4 if dtype == "float32" else 2
        flops = 2.0 * m * k * h + 2.0 * m * h * n
        if gated:
            flops += 2.0 * m * k * h
        bytes_unfused = (m * k + k * h * (2 if gated else 1) + m * h * (2 if gated else 1) + h * n + m * n) * bpp
        # hidden materialization in the unfused path
        bytes_unfused += 2 * m * h * bpp * (2 if gated else 1)

    point = RooflinePoint(
        label=label,
        flops=flops,
        bytes_moved=bytes_unfused,
        latency_ms=latency_ms,
        peak_tflops=peak_t,
        peak_gbps=peak_bw,
    )
    return {
        "point": point.as_dict(),
        "compute_peak": compute,
        "bandwidth_peak": bandwidth,
        "dims": {"M": m, "K": k, "N": n, "H": h},
        "dtype": dtype,
        "gated": gated,
        "theoretical": True,
    }
