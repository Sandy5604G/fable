"""Optimization, background jobs and kernel export."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException

from fable.api.jobs import jobs
from fable.api.schemas import ExportRequest, OptimizeRequest, SourceOptimizeRequest
from fable.api.workloads import build_source_model, build_template_model
from fable.compiler.codegen import generate_standalone
from fable.core.errors import FableError
from fable.engine import optimize_model

router = APIRouter(prefix="/api", tags=["optimize"])


def _run_optimize(request: OptimizeRequest, job=None) -> dict:
    model, x, device = build_template_model(request.template)
    if job is not None:
        jobs.update(job, progress=0.1, message="Captured template model; starting fusion pipeline.")
    result = optimize_model(
        model,
        (x,),
        device=device,
        strategy=request.strategy,
        max_candidates=request.max_candidates,
        warmup=request.warmup,
        reps=request.reps,
        autotune=request.autotune,
        benchmark=request.benchmark,
        verify=request.verify,
        persist=request.persist,
    )
    if job is not None:
        jobs.update(job, progress=0.95, message="Optimization finished; serialising report.")
    return result.as_dict()


@router.post("/optimize")
def optimize(request: OptimizeRequest) -> dict:
    if not request.background:
        try:
            return _run_optimize(request)
        except FableError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    def runner(job):
        return _run_optimize(request, job)

    job = jobs.submit("optimize", runner)
    return {"job_id": job.id, "status": job.status, "poll": f"/api/jobs/{job.id}"}


@router.post("/optimize/source")
def optimize_source(request: SourceOptimizeRequest) -> dict:
    if not request.confirm_execute:
        raise HTTPException(
            status_code=400,
            detail=(
                "Pasted source runs on this machine and is only executed when confirm_execute=true. "
                "Set it explicitly after reviewing the code."
            ),
        )
    try:
        model, inputs = build_source_model(request.source, request.batch, request.dtype)
        result = optimize_model(
            model,
            inputs,
            strategy=request.strategy,
            max_candidates=request.max_candidates,
            warmup=request.warmup,
            reps=request.reps,
            autotune=request.autotune,
            benchmark=request.benchmark,
            verify=request.verify,
            persist=request.persist,
        )
    except FableError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:  # user code failures are user-facing, not 500 noise
        raise HTTPException(status_code=400, detail=f"{type(exc).__name__}: {exc}") from exc
    return result.as_dict()


@router.get("/jobs")
def list_jobs(limit: int = 25) -> dict:
    return {"jobs": [job.as_dict(include_result=False) for job in jobs.list(limit)]}


@router.get("/jobs/{job_id}")
def get_job(job_id: str) -> dict:
    job = jobs.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Unknown job id")
    return job.as_dict(include_result=True)


@router.post("/jobs/{job_id}/cancel")
def cancel_job(job_id: str) -> dict:
    job = jobs.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Unknown job id")
    cancelled = jobs.cancel(job_id)
    return {
        "cancelled": cancelled,
        "status": job.status,
        "note": "CUDA kernels already running cannot be interrupted; the job finishes and is recorded.",
    }


@router.post("/export/kernel")
def export(request: ExportRequest) -> dict:
    try:
        model, x, device = build_template_model(request.template)
        result = optimize_model(
            model,
            (x,),
            device=device,
            strategy=request.strategy,
            max_candidates=request.max_candidates,
            warmup=5,
            reps=10,
            autotune=True,
            benchmark=True,
            verify=True,
            persist=False,
        )
        candidate = result.analysis.plan.candidate
        if not result.executed or candidate is None:
            raise FableError(
                result.analysis.plan.execution.get("reason")
                or "This template produced no executable fused kernel to export."
            )
        code = generate_standalone(
            candidate.kernel,
            dims=candidate.dims,
            dtype=candidate.dtype,
            activation=candidate.activation,
            gated=candidate.gated,
            config=result.best_config or result.analysis.plan.config,
            filename="exported_kernel.py",
        )
    except FableError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {
        "filename": f"{request.template.template}_{candidate.kernel}.py",
        "kernel": candidate.kernel,
        "dims": candidate.dims,
        "config": result.best_config or result.analysis.plan.config,
        "code": code,
        "note": "The exported file contains the real Triton kernel plus a self-check launcher; no speedup is embedded.",
    }
