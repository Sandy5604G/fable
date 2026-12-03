"""Reproducibility manifest derived from one stored experiment.

The manifest is provenance, not a promise. Every field is copied from the
record or computed from its stored evidence; values the record never captured
stay ``None`` and are named in ``missing``. Nothing is inferred from the
current machine, so a manifest exported from a GPU host stays truthful when it
is read on a CPU-only laptop.
"""

from __future__ import annotations

import hashlib
from datetime import datetime, timezone

from fable import __version__, store

MANIFEST_SCHEMA = "fable.repro.manifest/1"

_HARDWARE_KEYS = (
    "execution_host",
    "gpu_name",
    "gpu_vendor",
    "gpu_device_id",
    "compute_capability",
    "gpu_multiprocessor_count",
    "gpu_l2_cache_bytes",
    "gpu_total_memory_bytes",
    "cpu_name",
    "cpu_logical_cores",
    "cpu_total_memory_bytes",
)
_SOFTWARE_KEYS = (
    "fable_version",
    "torch_version",
    "torch_cuda_build",
    "torch_hip_build",
    "triton_version",
    "driver_version",
    "python_version",
    "os",
    "os_release",
    "deployment_mode",
)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _missing(value) -> bool:
    return value is None or value == "" or value == [] or value == {}


def _digest(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _kernel_hashes(evidence: list[dict]) -> list[str]:
    hashes: list[str] = []
    for item in evidence:
        for kernel in item.get("kernels") or []:
            digest = kernel.get("source_sha256")
            if digest and digest not in hashes:
                hashes.append(digest)
    return hashes


def _benchmark_summary(result: dict, evidence: list[dict]) -> dict:
    comparison = result.get("comparison") or {}
    samples = [
        len((item.get("bench") or {}).get("samples_ms") or [])
        for item in evidence
        if isinstance(item.get("bench"), dict)
    ]
    return {
        "baseline_median_ms": result.get("baseline_median_ms"),
        "candidate_median_ms": result.get("optimized_median_ms"),
        "ratio": comparison.get("speedup"),
        "latency_reduction_pct": comparison.get("latency_reduction_pct"),
        "baseline_label": comparison.get("baseline_label"),
        "candidate_label": comparison.get("optimized_label"),
        "samples_per_strategy": samples,
        "executed_device": result.get("device"),
        "executed_strategy": result.get("execution_strategy"),
    }


def _explanation_section(experiment_id: int) -> tuple[dict, dict]:
    from fable.research.why import why

    try:
        record = why(experiment_id)
    except Exception as exc:
        return (
            {"available": False, "reason": f"{type(exc).__name__}: {exc}"},
            {"available": False, "reason": f"{type(exc).__name__}: {exc}"},
        )
    headline = record.get("headline") or {}
    explanation = {
        "available": headline.get("class") is not None,
        "schema": record.get("schema"),
        "class": headline.get("class"),
        "label": headline.get("label"),
        "text": headline.get("text"),
        "candidate_strategy": headline.get("candidate_strategy"),
        "evidence_completeness": record.get("evidence_completeness"),
    }
    data_quality = record.get("data_quality") or {}
    prediction = {
        "evaluated": list(record.get("prediction_evaluations") or []),
        "note": "Only predictions already evaluated against this run are listed.",
    }
    return explanation, {"data_quality": data_quality, "prediction": prediction}


def build_manifest(experiment_id: int, *, generated_at: str | None = None) -> dict:
    """Return the reproducibility manifest for one stored experiment."""
    experiment_id = int(experiment_id)
    row = store.get_experiment(experiment_id)
    if row is None:
        raise LookupError(f"no experiment {experiment_id} in the store")

    environment = row.get("environment") or {}
    workload = row.get("workload") or {}
    result = row.get("result") or {}
    evidence = row.get("evidence") or []
    hashes = _kernel_hashes(evidence)

    explanation, extras = _explanation_section(experiment_id)
    data_quality = dict(extras.get("data_quality") or {})
    data_quality["quality_flags"] = list(row.get("quality_flags") or [])
    data_quality["origin"] = row.get("origin") or "local"
    data_quality["source_archive"] = row.get("source_archive")

    model_source = workload.get("model_source")
    manifest = {
        "schema": MANIFEST_SCHEMA,
        "generated_at": generated_at or _now(),
        "fable_version": __version__,
        "identity": {
            "experiment_id": experiment_id,
            "created_at": row.get("created_at"),
            "kind": row.get("kind"),
            "origin": row.get("origin") or "local",
            "source_archive": row.get("source_archive"),
            "installation_id": environment.get("installation_id"),
            "installation_id_source": environment.get("installation_id_source"),
            "hardware_fingerprint": environment.get("hardware_fingerprint"),
        },
        "hardware": {key: environment.get(key) for key in _HARDWARE_KEYS},
        "software": {key: environment.get(key) for key in _SOFTWARE_KEYS},
        "workload": {
            "model_class": workload.get("model_class"),
            "dims": workload.get("dims"),
            "dtype": workload.get("dtype"),
            "activation": workload.get("activation"),
            "gated": workload.get("gated"),
            "example_shapes": workload.get("example_shapes"),
            "param_shapes": workload.get("param_shapes"),
            "model_source_sha256": _digest(model_source) if isinstance(model_source, str) and model_source else None,
            "model_source_available": isinstance(model_source, str) and bool(model_source),
        },
        "kernel": {
            "name": row.get("kernel"),
            "autotune_strategy": row.get("strategy"),
            "executed_strategy": result.get("execution_strategy"),
            "config": row.get("config"),
            "source_sha256": hashes,
            "source_available": bool(hashes),
            "note": (
                "Triton source hashes are copied from stored strategy evidence; an empty list means "
                "the record did not capture compiled source."
            ),
        },
        "correctness": row.get("correctness") or None,
        "benchmark": _benchmark_summary(result, evidence),
        "timing_semantics": {
            "timer": "cuda_events" if environment.get("cuda_available") else "perf_counter",
            "baseline_backend": "pytorch",
            "candidate_backend": "triton",
            "first_call_reported_separately": True,
            "compile_time_ms": result.get("compile_time_ms"),
            "note": (
                "First-call and compile time include compilation and are not steady-state latency; "
                "they are reported separately from the benchmark medians."
            ),
        },
        "explanation": explanation,
        "prediction": extras.get("prediction") or {"evaluated": []},
        "impact": {
            "available": False,
            "reason": "Impact estimates are derived on demand and are not stored with the experiment.",
        },
        "data_quality": data_quality,
        "environment_schema": environment.get("schema"),
        "environment_revision": environment.get("revision"),
        "notes": row.get("notes"),
    }

    missing = []
    checks = {
        "identity.installation_id": manifest["identity"]["installation_id"],
        "identity.hardware_fingerprint": manifest["identity"]["hardware_fingerprint"],
        "hardware.gpu_name": manifest["hardware"]["gpu_name"],
        "workload.dims": manifest["workload"]["dims"],
        "workload.model_source": model_source,
        "kernel.config": manifest["kernel"]["config"],
        "kernel.source_sha256": hashes,
        "correctness": manifest["correctness"],
        "benchmark.baseline_median_ms": manifest["benchmark"]["baseline_median_ms"],
        "benchmark.candidate_median_ms": manifest["benchmark"]["candidate_median_ms"],
        "explanation.class": explanation.get("class"),
    }
    for name, value in checks.items():
        if _missing(value):
            missing.append(name)
    manifest["missing"] = missing
    manifest["reproduction_ready"] = not any(
        name in missing
        for name in (
            "workload.dims",
            "kernel.config",
            "kernel.source_sha256",
            "benchmark.baseline_median_ms",
            "benchmark.candidate_median_ms",
        )
    )
    return manifest


def render_text(manifest: dict) -> str:
    lines = [
        f"FABLE reproducibility manifest - experiment {manifest['identity']['experiment_id']}",
        f"  kernel: {manifest['kernel']['name']}  strategy: {manifest['kernel']['executed_strategy']}",
        f"  workload: {manifest['workload']['model_class']} dims={manifest['workload']['dims']} "
        f"dtype={manifest['workload']['dtype']}",
        f"  hardware: {manifest['hardware']['gpu_name'] or 'not recorded'} "
        f"fingerprint={manifest['identity']['hardware_fingerprint'] or 'not recorded'}",
        f"  software: torch={manifest['software']['torch_version']} "
        f"triton={manifest['software']['triton_version']}",
        f"  benchmark: baseline={manifest['benchmark']['baseline_median_ms']} ms "
        f"candidate={manifest['benchmark']['candidate_median_ms']} ms "
        f"ratio={manifest['benchmark']['ratio']}",
        f"  reproduction-ready: {manifest['reproduction_ready']}",
    ]
    if manifest["missing"]:
        lines.append("  missing provenance: " + ", ".join(manifest["missing"]))
    return "\n".join(lines)
