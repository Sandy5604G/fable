"""Analysis, templates, kernel catalogue, memory and roofline routes."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException

from fable.analysis.memory import graph_traffic
from fable.analysis.roofline import analyze_workload, peak_bandwidth_gbps, peak_compute_tflops
from fable.api.schemas import AnalyzeRequest, MemoryRequest, TemplateWorkload
from fable.api.workloads import build_template_model, template_spec
from fable.capture.templates import template_catalog
from fable.compiler.patterns import PATTERN_CATALOG
from fable.core.device import resolve_device
from fable.core.errors import FableError
from fable.engine import analyze_model, analyze_source
from fable.hardware import plan_execution
from fable.kernels.triton_ops import TRITON_AVAILABLE, helper_sources, kernel_source

router = APIRouter(prefix="/api", tags=["analysis"])

_KERNEL_CATALOG = [
    {
        "name": "fused_mlp",
        "label": "Fully fused MLP",
        "description": "Linear -> activation [-> gated multiply] -> Linear in one kernel; the hidden "
        "activation stays in registers. Supports GELU, ReLU, SiLU, tanh-GELU and biases.",
        "implemented": True,
    },
    {
        "name": "matmul",
        "label": "Tiled GEMM",
        "description": "Masked tiled matrix multiplication with FP32 accumulators; FP32 uses IEEE dot precision.",
        "implemented": True,
    },
    {
        "name": "gated_elementwise",
        "label": "Gated elementwise",
        "description": "act(gate) * up over arbitrary element counts.",
        "implemented": True,
    },
    {
        "name": "activation",
        "label": "Activation",
        "description": "Elementwise GELU / ReLU / SiLU / tanh-GELU.",
        "implemented": True,
    },
    {
        "name": "softmax",
        "label": "Row softmax",
        "description": "Numerically stable row-wise softmax over the last dimension.",
        "implemented": True,
    },
    {
        "name": "layernorm",
        "label": "LayerNorm",
        "description": "Row-wise LayerNorm with optional affine parameters.",
        "implemented": True,
    },
    {
        "name": "flash_attention",
        "label": "Attention",
        "description": "Planned. Attention blocks are analysed but not lowered yet.",
        "implemented": False,
    },
]


@router.post("/analyze")
def analyze(request: AnalyzeRequest) -> dict:
    try:
        requested_device = None
        dtype = "float32"
        if request.template is not None:
            requested_device = request.template.device
            dtype = request.template.dtype
            model, x, _ = build_template_model(
                TemplateWorkload(
                    template=request.template.template,
                    dims=request.template.dims,
                    batch=request.template.batch,
                    seq=request.template.seq,
                    dtype="float32",
                    device="cpu",
                )
            )
            result = analyze_model(model, (x,), device="cpu")
        elif request.source is not None:
            result = analyze_source(source=request.source)
        else:
            result = analyze_source(file_path=request.file_path)
        result.execution_plan = plan_execution(
            requested_device, dtype=dtype, analysis_only=True
        ).as_dict()
    except FableError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:  # capture failures are user-facing, not 500 noise
        raise HTTPException(status_code=400, detail=f"{type(exc).__name__}: {exc}") from exc
    return result.as_dict()


@router.post("/memory")
def memory(request: MemoryRequest) -> dict:
    try:
        model, x, _ = build_template_model(
            TemplateWorkload(
                template=request.template.template,
                dims=request.template.dims,
                batch=request.template.batch,
                seq=request.template.seq,
                device="cpu",
            )
        )
        analysis = analyze_model(model, (x,), device="cpu")
    except FableError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    traffic = graph_traffic(analysis.capture.graph)
    candidate = analysis.plan.candidate
    return {
        "graph_traffic": traffic,
        "candidate_traffic": analysis.plan.traffic,
        "dims": candidate.dims if candidate else None,
        "theoretical": True,
        "note": "Byte counts are analytical (tensor sizes x dtype). DRAM traffic is not measured.",
    }


@router.get("/roofline/peaks")
def roofline_peaks(dtype: str = "float32") -> dict:
    return {"compute": peak_compute_tflops(dtype), "bandwidth": peak_bandwidth_gbps()}


@router.get("/roofline")
def roofline(
    m: int = 512,
    k: int = 1024,
    n: int = 1024,
    h: int | None = 2048,
    dtype: str = "float32",
    gated: bool = False,
    latency_ms: float | None = None,
) -> dict:
    return analyze_workload(m=m, k=k, n=n, h=h, dtype=dtype, gated=gated, latency_ms=latency_ms, label="mlp")


@router.get("/templates")
def templates() -> dict:
    return {"templates": template_catalog()}


@router.get("/templates/{key}")
def template_detail(key: str) -> dict:
    try:
        return template_spec(key)
    except FableError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.get("/patterns")
def patterns() -> dict:
    return {"patterns": PATTERN_CATALOG}


@router.get("/kernels")
def kernels() -> dict:
    return {
        "kernels": _KERNEL_CATALOG,
        "triton_available": TRITON_AVAILABLE,
        "note": "Kernel sources shown in the UI are read from the live Triton JIT objects.",
    }


@router.get("/kernels/{name}/source")
def kernel_detail(name: str) -> dict:
    try:
        source = kernel_source(name)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except FableError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    return {"name": name, "source": source, "helpers": helper_sources()}


@router.get("/device/resolve")
def device_resolve(requested: str = "auto") -> dict:
    try:
        return {"requested": requested, "resolved": resolve_device(requested)}
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
