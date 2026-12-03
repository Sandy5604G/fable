"""Hardware-aware ``/api/v1`` routes.

Every response describes the backend execution machine. Device selection is
validated against devices that were actually probed; requests that cannot be
satisfied return a structured 400 rather than a silent substitution.
"""

from __future__ import annotations

from fastapi import APIRouter, HTTPException, Query

from fable.api.jobs import jobs
from fable.api.routes.core import analyze as analyze_endpoint
from fable.api.routes.optimize import _run_optimize
from fable.api.schemas import AnalyzeRequest, OptimizeRequest
from fable.api.schemas_v1 import (
    AnalysisResponse,
    BenchmarkOut,
    CapabilitiesOut,
    DeviceSelectRequest,
    DeviceSelectResponse,
    DevicesOut,
    EnvironmentOut,
    ExecutionPlanOut,
    HardwareOut,
    JobResponse,
    OptimizeResponse,
)
from fable.config import settings
from fable.core.errors import FableError
from fable.hardware import hardware_snapshot, set_device_override
from fable.hardware import estimate_mlp_bytes, plan_execution
from fable.store import get_experiment

router = APIRouter(prefix="/api/v1", tags=["v1"])


def _snapshot(refresh: bool = False, requested: str | None = None):
    try:
        return hardware_snapshot(refresh=refresh, requested=requested)
    except FableError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.get("/system/hardware", response_model=HardwareOut)
def system_hardware(
    refresh: bool = Query(False, description="Re-probe the machine instead of using the short cache."),
    requested: str | None = Query(None, description="auto, cpu, cuda or cuda:<index>."),
) -> dict:
    return _snapshot(refresh=refresh, requested=requested).as_dict()


@router.get("/system/environment", response_model=EnvironmentOut)
def system_environment() -> dict:
    snapshot = _snapshot()
    return {
        "timestamp": snapshot.timestamp,
        "software": snapshot.software.as_dict(),
        "cpu": snapshot.cpu.as_dict(),
        "deployment": snapshot.deployment.as_dict(),
        "notes": snapshot.notes,
    }


@router.get("/system/capabilities", response_model=CapabilitiesOut)
def system_capabilities() -> dict:
    return _snapshot().capabilities


@router.get("/system/devices", response_model=DevicesOut)
def system_devices() -> dict:
    snapshot = _snapshot()
    return {
        "timestamp": snapshot.timestamp,
        "selection": snapshot.selection.as_dict(),
        "devices": [device.as_dict() for device in snapshot.devices],
    }


@router.post("/system/device/select", response_model=DeviceSelectResponse)
def system_device_select(request: DeviceSelectRequest) -> dict:
    try:
        selection = set_device_override(request.device)
    except FableError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    snapshot = hardware_snapshot()
    return {"selection": selection.as_dict(), "capabilities": snapshot.capabilities}


@router.get("/system/plan", response_model=ExecutionPlanOut)
def system_plan(
    m: int = Query(128, ge=1, le=settings.api_max_benchmark_m),
    k: int = Query(1024, ge=1, le=settings.api_max_benchmark_k),
    h: int = Query(2048, ge=1, le=settings.api_max_benchmark_h),
    n: int = Query(1024, ge=1, le=settings.api_max_benchmark_n),
    dtype: str = Query("float32", pattern=r"^(float32|float16|bfloat16)$"),
    gated: bool = False,
    requested: str | None = Query(None, description="auto, cpu, cuda or cuda:<index>."),
) -> dict:
    """Capability and memory preview for a workload without executing it."""
    required = estimate_mlp_bytes(m, k, h, n, dtype, gated)
    return plan_execution(
        requested,
        dtype=dtype,
        required_bytes=required,
        requires_triton=True,
    ).as_dict()


@router.post("/compiler/analyze", response_model=AnalysisResponse)
def compiler_analyze(request: AnalyzeRequest) -> dict:
    return analyze_endpoint(request)


@router.post("/compiler/optimize", response_model=OptimizeResponse)
def compiler_optimize(request: OptimizeRequest) -> dict:
    if not request.background:
        try:
            return _run_optimize(request)
        except FableError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    def runner(job):
        return _run_optimize(request, job)

    job = jobs.submit("optimize", runner)
    return {
        "job_id": job.id,
        "status": job.status,
        "poll": f"/api/v1/compiler/jobs/{job.id}",
        "note": "Poll the job; compilation, verification and benchmark stages report their own failures.",
    }


@router.get("/compiler/jobs/{job_id}", response_model=JobResponse)
def compiler_job(job_id: str) -> dict:
    job = jobs.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Unknown job id")
    return job.as_dict(include_result=True)


@router.get("/benchmark/{benchmark_id}", response_model=BenchmarkOut)
def benchmark(benchmark_id: int) -> dict:
    record = get_experiment(benchmark_id)
    if record is None:
        raise HTTPException(status_code=404, detail=f"No stored benchmark or experiment with id {benchmark_id}.")
    return {
        "benchmark_id": benchmark_id,
        "source": "experiment_store",
        "kind": record.get("kind"),
        "kernel": record.get("kernel"),
        "workload": record.get("workload"),
        "config": record.get("config"),
        "result": record.get("result"),
        "correctness": record.get("correctness"),
        "environment": record.get("environment"),
        "evidence": record.get("evidence") or [],
        "quality_flags": record.get("quality_flags") or [],
        "created_at": record.get("created_at"),
        "note": (
            "This record contains measured values persisted with the environment that produced them. "
            "The first call (including compilation) is reported separately from steady-state latency; "
            "no compile-only or launch-overhead figure is claimed."
        ),
    }
