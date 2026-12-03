"""Inference routes: Qwen streaming generation and the vLLM probe."""

from __future__ import annotations

import json

from fastapi import APIRouter, HTTPException
from fastapi.responses import StreamingResponse

from fable.api.jobs import jobs
from fable.api.schemas import InferenceLoadRequest, InferenceRequest
from fable.inference.qwen import engine, inference_status
from fable.inference.vllm_adapter import probe_vllm, validate_deployment_artifacts
from fable.kernels.triton_ops import kernel_source

router = APIRouter(prefix="/api/inference", tags=["inference"])


@router.get("/status")
def status() -> dict:
    return inference_status()


@router.post("/load")
def load(request: InferenceLoadRequest) -> dict:
    if engine.status.state == "ready":
        return {"status": "already_loaded", "engine": engine.status.as_dict()}
    if engine.status.state == "loading":
        return {"status": "loading", "engine": engine.status.as_dict()}

    def runner(job):
        jobs.update(job, progress=0.1, message="Downloading/loading weights (this can take minutes).")
        result = engine.load(request.model_id, request.dtype)
        if result["state"] != "ready":
            raise RuntimeError(result.get("last_error") or "Model failed to load")
        jobs.update(job, progress=1.0, message="Model ready.")
        return result

    job = jobs.submit("inference_load", runner)
    return {"job_id": job.id, "status": job.status, "poll": f"/api/jobs/{job.id}"}


@router.post("/unload")
def unload() -> dict:
    return engine.unload()


def _sse(event: dict) -> str:
    return f"data: {json.dumps(event, ensure_ascii=False)}\n\n"


@router.post("/generate")
def generate(request: InferenceRequest):
    if engine.status.state != "ready":
        raise HTTPException(
            status_code=409,
            detail=f"Model is not ready (state: {engine.status.state}). "
            f"{engine.status.last_error or 'Call /api/inference/load first.'}",
        )

    if not request.stream:
        try:
            return engine.generate(
                request.prompt,
                max_new_tokens=request.max_new_tokens,
                temperature=request.temperature,
                top_p=request.top_p,
            )
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"{type(exc).__name__}: {exc}") from exc

    def event_stream():
        try:
            for event in engine.generate_stream(
                request.prompt,
                max_new_tokens=request.max_new_tokens,
                temperature=request.temperature,
                top_p=request.top_p,
            ):
                yield _sse(event)
        except Exception as exc:
            yield _sse({"type": "error", "error": f"{type(exc).__name__}: {exc}"})

    return StreamingResponse(event_stream(), media_type="text/event-stream")


@router.get("/vllm/status")
def vllm_status() -> dict:
    probe = probe_vllm()
    return {
        "vllm": probe,
        "adapter_state": "experimental_and_unverified",
        "note": "FABLE never reports a vLLM deployment unless vLLM actually accepted the artifacts.",
    }


@router.post("/vllm/deploy")
def vllm_deploy(payload: dict | None = None) -> dict:
    payload = payload or {}
    try:
        source = kernel_source(payload.get("kernel", "fused_mlp"))
    except Exception:
        source = None
    return validate_deployment_artifacts(kernel_source=source, model_id=payload.get("model", "Qwen/Qwen2.5-0.5B-Instruct"))
