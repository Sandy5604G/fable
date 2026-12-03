"""Phase 7 read-only research and impact endpoints.

These routes expose Phases 3-6 to the dashboard. They read the store and
compute on demand; none of them writes, benchmarks or keeps a cache. Every
refused request comes back as a structured 400 with the reason, and missing
data appears as null or an ``unavailable`` section rather than a default.
"""

from __future__ import annotations

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from fable import store
from fable.benchmark.harness import environment_snapshot
from fable.explanation.validate import ExplanationError
from fable.impact import (
    ImpactError, amdahl_analysis, build_report, capacity_exploration, facts,
    model_impact, simulate, to_csv, to_json, to_markdown,
)
from fable.impact.tradeoff import analyze as tradeoff_analysis
from fable.prediction.metrics import prediction_metrics
from fable.research import (
    build_index, catalogue, detail, discover, generate, knowledge, overview,
    search, why,
)

router = APIRouter(prefix="/api", tags=["research"])

_ENVIRONMENT_FIELDS = (
    "gpu_name", "gpu_vendor", "compute_capability", "gpu_multiprocessor_count",
    "torch_version", "triton_version", "cuda_version", "cuda_available",
    "hardware_fingerprint", "installation_id", "platform",
)


def _impact_error(exc: ImpactError) -> HTTPException:
    return HTTPException(status_code=400, detail=str(exc))


def _entry_summary(entry: dict) -> dict:
    performance = entry.get("performance") or {}
    return {
        "experiment_id": entry["experiment_id"],
        "created_at": entry["created_at"],
        "kernel": entry.get("kernel"),
        "origin": entry.get("origin") or "local",
        "dims": entry.get("dims"),
        "dtype": entry.get("dtype"),
        "strategy": performance.get("candidate_strategy"),
        "baseline_median_ms": performance.get("baseline_median_ms"),
        "candidate_median_ms": performance.get("candidate_median_ms"),
        "ratio": performance.get("ratio"),
        "correctness": (entry.get("correctness") or {}).get("status"),
        "flag_codes": entry.get("flag_codes") or [],
        "explanation_available": bool((entry.get("explanation") or {}).get("available")),
        "explanation_verdict": (entry.get("explanation") or {}).get("verdict"),
    }


@router.get("/research/overview")
def research_overview() -> dict:
    entries = build_index()
    summary = overview(entries)
    environment = environment_snapshot()
    evaluations = store.list_evaluations(limit=100000)
    return {
        "schema": "fable.research.overview/1",
        "environment": {name: environment.get(name) for name in _ENVIRONMENT_FIELDS},
        "store": store.integrity_report(),
        "counts": {
            "experiments": summary["experiments"],
            "evidence_rows": sum(entry.get("evidence_rows") or 0 for entry in entries),
            "explanations_available": sum(
                1 for entry in entries if (entry.get("explanation") or {}).get("available")
            ),
            "evaluated_predictions": len(evaluations),
            "registered_predictions": len(store.list_predictions(limit=100000)),
            "imported_experiments": sum(1 for entry in entries if (entry.get("origin") or "local") == "imported"),
        },
        "by_kernel": summary["by_kernel"],
        "by_correctness": summary["by_correctness"],
        "exclusions": summary["exclusions"],
        "hardware_groups": summary["hardware_groups"],
        "recent": [_entry_summary(entry) for entry in entries[-8:][::-1]],
    }


@router.get("/research/atlas")
def research_atlas(
    m: int | None = None,
    k: int | None = None,
    h: int | None = None,
    n: int | None = None,
    activation: str | None = None,
    gated: bool | None = None,
    kernel: str | None = None,
    dtype: str | None = None,
    kind: str | None = None,
    block_m: int | None = None,
    block_n: int | None = None,
    warps: int | None = None,
    stages: int | None = None,
    gpu: str | None = None,
    sm_count: int | None = None,
    fingerprint: str | None = None,
    compute_capability: str | None = None,
    strategy: str | None = None,
    correctness: str | None = None,
    min_ratio: float | None = None,
    max_ratio: float | None = None,
    cause: str | None = None,
    cause_status: str | None = None,
    prediction_method: str | None = None,
    prediction_agreement: str | None = None,
    quality: str | None = None,
) -> dict:
    filters = {
        name: value
        for name, value in {
            "m": m, "k": k, "h": h, "n": n, "activation": activation, "gated": gated,
            "kernel": kernel, "dtype": dtype, "kind": kind, "block_m": block_m,
            "block_n": block_n, "warps": warps, "stages": stages, "gpu": gpu,
            "sm_count": sm_count, "fingerprint": fingerprint,
            "compute_capability": compute_capability, "strategy": strategy,
            "correctness": correctness, "min_ratio": min_ratio, "max_ratio": max_ratio,
            "cause": cause, "cause_status": cause_status,
            "prediction_method": prediction_method,
            "prediction_agreement": prediction_agreement, "quality": quality,
        }.items()
        if value is not None
    }
    try:
        return search(build_index(), **filters)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.get("/research/experiments/{experiment_id}")
def research_experiment(experiment_id: int) -> dict:
    try:
        record = detail(experiment_id)
    except LookupError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    try:
        why_record = why(experiment_id)
    except ExplanationError as exc:
        why_record = {"available": False, "reason": str(exc)}
    except LookupError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return {"detail": record, "why": why_record}


@router.get("/research/failures")
def research_failures() -> dict:
    return catalogue(build_index())


@router.get("/research/predictions")
def research_predictions() -> dict:
    metrics = prediction_metrics()
    evaluations = []
    registrations = {r["prediction_id"]: r for r in store.list_predictions(limit=100000)}
    for evaluation in store.list_evaluations(limit=100000):
        registration = registrations.get(evaluation.get("prediction_id")) or {}
        prediction = (registration.get("registration") or {}).get("prediction") or {}
        context = (registration.get("registration") or {}).get("context") or {}
        evaluations.append(
            {
                "prediction_id": evaluation.get("prediction_id"),
                "experiment_id": evaluation.get("experiment_id"),
                "method": context.get("method"),
                "predicted_direction": prediction.get("predicted_direction"),
                "confidence": prediction.get("confidence"),
                "registered_at": prediction.get("registered_at"),
                "temporal_classification": evaluation.get("temporal_classification"),
                "excluded_reason": evaluation.get("excluded_reason"),
                "direction": evaluation.get("direction"),
                "magnitude": evaluation.get("magnitude"),
                "mechanisms": evaluation.get("mechanisms"),
                "evaluated_at": evaluation.get("evaluated_at"),
            }
        )
    return {
        "registrations": [
            {
                "prediction_id": r["prediction_id"],
                "method": ((r.get("registration") or {}).get("context") or {}).get("method"),
                "prediction": (r.get("registration") or {}).get("prediction"),
                "registered_at": r.get("created_at"),
            }
            for r in registrations.values()
        ],
        "evaluations": evaluations,
        "metrics": metrics,
        "note": (
            "Insufficient sample — no eligible evaluated predictions yet."
            if metrics["direction"]["scored"] == 0
            else None
        ),
    }


@router.get("/research/hardware")
def research_hardware() -> dict:
    return knowledge(build_index())


@router.get("/research/insights")
def research_insights() -> dict:
    entries = build_index()
    patterns = discover(entries)
    return {"patterns": patterns, "insights": generate(entries, patterns, knowledge(entries))}


class SimulateRequest(BaseModel):
    experiment_id: int | None = None
    strategy: str | None = None
    baseline_ms: float | None = None
    candidate_ms: float | None = None
    executions_per_request: int = 1
    requests: int = 1
    optimized_fraction: float | None = None


class AmdahlRequest(BaseModel):
    experiment_id: int | None = None
    strategy: str | None = None
    kernel_speedup: float | None = None
    optimized_fraction: float | None = None


class CapacityRequest(BaseModel):
    experiment_id: int | None = None
    strategy: str | None = None
    baseline_ms: float | None = None
    candidate_ms: float | None = None
    utilization: float | None = None
    concurrency: int = 1
    horizon_hours: float = 1.0


class DeploymentRequest(BaseModel):
    experiment_id: int | None = None
    strategy: str | None = None
    kernel_speedup: float | None = None
    model_name: str | None = None
    model_baseline_ms: float | None = None
    optimized_fraction: float | None = None
    request_volume: int | None = None
    batch_size: int | None = None


class TradeoffRequest(BaseModel):
    experiment_id: int


class ReportRequest(BaseModel):
    impacts: list[dict]


@router.get("/impact/candidates")
def impact_candidates() -> dict:
    usable, refused = [], []
    for row in store.list_experiments(limit=100000):
        try:
            measured = facts(row["id"])
        except ImpactError as exc:
            refused.append({"experiment_id": row["id"], "reason": exc.message})
            continue
        usable.append(
            {
                "experiment_id": measured["experiment_id"],
                "kernel": measured["kernel"],
                "strategy": measured["strategy"],
                "baseline_median_ms": measured["baseline_median_ms"],
                "candidate_median_ms": measured["candidate_median_ms"],
                "ratio": measured["ratio"],
                "hardware_fingerprint": measured["hardware"].get("hardware_fingerprint"),
            }
        )
    return {"usable": usable, "refused": refused}


@router.post("/impact/simulate")
def impact_simulate(body: SimulateRequest) -> dict:
    try:
        return simulate(**body.model_dump())
    except ImpactError as exc:
        raise _impact_error(exc) from exc


@router.post("/impact/amdahl")
def impact_amdahl(body: AmdahlRequest) -> dict:
    try:
        return amdahl_analysis(**body.model_dump())
    except ImpactError as exc:
        raise _impact_error(exc) from exc


@router.post("/impact/capacity")
def impact_capacity(body: CapacityRequest) -> dict:
    try:
        return capacity_exploration(**body.model_dump())
    except ImpactError as exc:
        raise _impact_error(exc) from exc


@router.post("/impact/deployment")
def impact_deployment(body: DeploymentRequest) -> dict:
    try:
        return model_impact(**body.model_dump())
    except ImpactError as exc:
        raise _impact_error(exc) from exc


@router.post("/impact/tradeoff")
def impact_tradeoff(body: TradeoffRequest) -> dict:
    try:
        return tradeoff_analysis(body.experiment_id)
    except ImpactError as exc:
        raise _impact_error(exc) from exc


@router.post("/impact/report")
def impact_report(body: ReportRequest) -> dict:
    try:
        report = build_report(body.impacts)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {
        "report": report,
        "json": to_json(report),
        "csv": to_csv(report),
        "markdown": to_markdown(report),
    }
