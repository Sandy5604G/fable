"""Reproduction workflow: compare, reconstruct, re-execute, compare again.

The workflow never treats "could not execute" as a failed reproduction. Each
run ends in exactly one outcome: reproduced, reproduced with performance
variation, correctness mismatch, environment incompatible, execution
unavailable, or insufficient original evidence. Reconstruction is only
attempted when the stored record contains the model source and parameter
shapes needed to rebuild it; no workload is guessed from its name.
"""

from __future__ import annotations

from datetime import datetime, timezone

import torch

from fable import __version__
from fable.benchmark.harness import environment_snapshot, measure
from fable.config import settings
from fable.core.identity import installation_identity
from fable.repro.manifest import build_manifest

REPRODUCTION_SCHEMA = "fable.repro.reproduction/1"
VARIATION_THRESHOLD = 0.10

OUTCOME_LABELS = {
    "reproduced": "Reproduced successfully",
    "reproduced_with_variation": "Reproduced with performance variation",
    "correctness_mismatch": "Correctness mismatch",
    "environment_incompatible": "Environment incompatible",
    "execution_unavailable": "Execution unavailable",
    "insufficient_evidence": "Insufficient original evidence",
    "not_attempted": "Not attempted (comparison only)",
}


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _find_field(mapping: dict, key: str):
    if key == "cuda_build":
        return (mapping or {}).get("torch_cuda_build")
    return (mapping or {}).get(key)


def compare_environment(manifest: dict, current: dict | None = None) -> dict:
    """Compare the recorded environment with this installation, field by field."""
    current = current or environment_snapshot()
    hardware = manifest.get("hardware") or {}
    software = manifest.get("software") or {}
    identity = manifest.get("identity") or {}
    fields = {
        "torch_version": (_find_field(software, "torch_version"), current.get("torch_version")),
        "triton_version": (_find_field(software, "triton_version"), current.get("triton_version")),
        "driver_version": (_find_field(software, "driver_version"), current.get("driver_version")),
        "cuda_build": (_find_field(software, "cuda_build"), current.get("torch_cuda_build")),
        "gpu_name": (_find_field(hardware, "gpu_name"), current.get("gpu_name")),
        "compute_capability": (
            _find_field(hardware, "compute_capability"),
            current.get("compute_capability"),
        ),
        "python_version": (_find_field(software, "python_version"), current.get("python_version")),
        "os": (_find_field(software, "os"), current.get("os")),
    }
    rows = []
    for name, (recorded, now) in fields.items():
        if recorded in (None, ""):
            status = "unknown_original"
        elif now in (None, ""):
            status = "unknown_current"
        else:
            status = "match" if str(recorded) == str(now) else "differ"
        rows.append({"field": name, "recorded": recorded, "current": now, "status": status})

    recorded_fingerprint = identity.get("hardware_fingerprint")
    current_fingerprint = current.get("hardware_fingerprint")
    if not recorded_fingerprint or not current_fingerprint:
        fingerprint_match = None
    else:
        fingerprint_match = recorded_fingerprint == current_fingerprint

    try:
        recorded_installation = identity.get("installation_id")
        current_installation = current.get("installation_id")
        if current_installation is None:
            current_installation = installation_identity().get("installation_id")
    except Exception:
        recorded_installation = identity.get("installation_id")
        current_installation = current.get("installation_id")
    same_installation = (
        True
        if recorded_installation and current_installation and recorded_installation == current_installation
        else (False if recorded_installation and current_installation else None)
    )
    software_match = all(row["status"] == "match" for row in rows if row["status"] != "unknown_current")
    if fingerprint_match is None:
        reproduction_class = "undetermined"
    elif not fingerprint_match:
        reproduction_class = "cross_environment"
    elif same_installation and software_match:
        reproduction_class = "same_environment"
    else:
        reproduction_class = "same_hardware_different_installation"

    return {
        "reproduction_class": reproduction_class,
        "hardware_fingerprint_match": fingerprint_match,
        "same_installation": same_installation,
        "software_match": software_match,
        "fields": rows,
        "current_environment": {
            key: current.get(key)
            for key in (
                "fable_version",
                "torch_version",
                "torch_cuda_build",
                "triton_version",
                "driver_version",
                "gpu_name",
                "compute_capability",
                "cuda_available",
                "python_version",
                "os",
                "hardware_fingerprint",
                "installation_id",
            )
        },
        "note": (
            "Cross-environment timing is descriptive, not a controlled reproduction; "
            "matching hardware is required before a performance difference can be attributed "
            "to this installation."
            if reproduction_class in ("cross_environment", "undetermined")
            else "The recorded hardware fingerprint matches this machine."
        ),
    }


def _preflight(manifest: dict, comparison: dict) -> tuple[str | None, str | None, list[str]]:
    workload = manifest.get("workload") or {}
    kernel = manifest.get("kernel") or {}
    benchmark = manifest.get("benchmark") or {}
    software = manifest.get("software") or {}
    hardware = manifest.get("hardware") or {}
    missing: list[str] = []
    for name, value in (
        ("workload.dims", workload.get("dims")),
        ("workload.example_shapes", workload.get("example_shapes")),
        ("workload.model_source", workload.get("model_source_available")),
        ("workload.param_shapes", workload.get("param_shapes")),
        ("kernel.executed_strategy", kernel.get("executed_strategy")),
        ("kernel.source_sha256", kernel.get("source_sha256")),
        ("benchmark.baseline_median_ms", benchmark.get("baseline_median_ms")),
        ("benchmark.candidate_median_ms", benchmark.get("candidate_median_ms")),
    ):
        if value in (None, "", [], {}, False):
            missing.append(name)
    strategy = kernel.get("executed_strategy")
    if strategy == "single_kernel" and not kernel.get("config"):
        missing.append("kernel.config")
    if missing:
        return (
            "insufficient_evidence",
            "The record does not contain everything needed to rebuild and rerun it: "
            + ", ".join(missing),
            missing,
        )

    original_cuda = hardware.get("gpu_name") and (manifest.get("timing_semantics") or {}).get("timer") == "cuda_events"
    if not original_cuda:
        return (
            "insufficient_evidence",
            "The original record does not describe a CUDA Triton run; there is no kernel execution to reproduce.",
            ["original.cuda_execution"],
        )
    current = comparison["current_environment"]
    if not current.get("cuda_available"):
        return (
            "execution_unavailable",
            "This installation has no CUDA device. The record is preserved and can be compared, "
            "but the kernel cannot be executed or declared reproduced.",
            [],
        )
    if not current.get("triton_version"):
        return (
            "execution_unavailable",
            "Triton is not installed here, so the recorded Triton kernel cannot be executed.",
            [],
        )
    from fable.core.device import get_gpu_info

    gpu = get_gpu_info()
    if gpu.available and (gpu.vendor or "").upper() != "NVIDIA":
        return (
            "environment_incompatible",
            f"The current GPU is {gpu.name or 'unknown, non-NVIDIA'}; FABLE kernels "
            "are only validated on NVIDIA CUDA.",
            [],
        )
    return None, None, []


def _reconstruct_model(record: dict) -> tuple[torch.nn.Module | None, str | None]:
    workload = record.get("workload") or {}
    source = workload.get("model_source")
    model_class = workload.get("model_class")
    expected = workload.get("param_shapes")
    if not isinstance(source, str) or not source.strip():
        return None, "the record has no model source"
    if not isinstance(expected, dict) or not expected:
        return None, "the record has no parameter shapes to validate reconstruction"

    namespace: dict = {"torch": torch, "nn": torch.nn, "F": torch.nn.functional}
    try:
        exec(compile(source, f"<experiment {record.get('id')}>", "exec"), namespace)  # noqa: S102
    except Exception as exc:
        return None, f"model source could not be executed ({type(exc).__name__}: {exc})"
    model_type = namespace.get(str(model_class))
    if not (isinstance(model_type, type) and issubclass(model_type, torch.nn.Module)):
        return None, f"model class {model_class!r} was not defined by the stored source"
    try:
        torch.manual_seed(0)
        model = model_type()
    except Exception as exc:
        return None, f"model constructor failed ({type(exc).__name__}: {exc})"
    actual = {name: [int(dim) for dim in param.shape] for name, param in model.named_parameters()}
    expected_shapes = {str(name): [int(dim) for dim in shape] for name, shape in expected.items()}
    if actual != expected_shapes:
        return None, "the reconstructed model's parameter shapes differ from the recorded shapes"
    return model, None


def _execute(
    record: dict,
    manifest: dict,
    *,
    warmup: int,
    reps: int,
) -> dict:
    from fable.compiler.executor import CandidateExecutor
    from fable.correctness.metrics import compare_tensors
    from fable.engine import _time_first_call, analyze_model

    model, problem = _reconstruct_model(record)
    if model is None:
        return {"error": "insufficient_evidence", "reason": problem}
    device = "cuda:0"
    model.eval()
    model.to(device)
    shapes = (manifest["workload"].get("example_shapes") or [])
    try:
        inputs = tuple(torch.randn(*shape, dtype=torch.float32, device=device) for shape in shapes)
    except Exception as exc:
        return {
            "error": "insufficient_evidence",
            "reason": f"stored example shapes could not be turned into inputs ({type(exc).__name__}: {exc})",
        }
    try:
        analysis = analyze_model(model, inputs, device=device)
    except Exception as exc:
        return {
            "error": "insufficient_evidence",
            "reason": f"the reconstructed model could not be analyzed ({type(exc).__name__}: {exc})",
        }
    candidate = analysis.plan.candidate
    if candidate is None or candidate.kernel != manifest["kernel"].get("name"):
        return {
            "error": "environment_incompatible",
            "reason": "the reconstructed workload produced a different fusion candidate than the record",
        }
    executor = CandidateExecutor(model, inputs, analysis.capture.graph, candidate, device=device)
    config = manifest["kernel"].get("config") or None
    strategy = manifest["kernel"].get("executed_strategy")
    if strategy == "block_pipeline":
        def call():
            return executor.forward(strategy="block")
        strategy_used = "block_pipeline"
        config_used = None
    elif strategy == "single_kernel":
        def call():
            return executor.forward(config=config)
        strategy_used = "single_kernel"
        config_used = config
    else:
        return {
            "error": "insufficient_evidence",
            "reason": f"recorded execution strategy {strategy!r} is not supported by the reproduction runner",
        }

    try:
        output, first_call_ms = _time_first_call(call, device=device)
        reference = executor.reference()
        correctness = compare_tensors(reference, output)
        baseline = measure(
            executor.reference,
            label="pytorch_reference",
            device=device,
            warmup=warmup,
            reps=reps,
            backend="pytorch",
            dims=candidate.dims,
            dtype="float32",
        )
        candidate_bench = measure(
            call,
            label=f"fable_{strategy_used}",
            device=device,
            warmup=warmup,
            reps=reps,
            compile_time_ms=first_call_ms,
            first_call_ms=first_call_ms,
            backend="triton",
            dims=candidate.dims,
            dtype="float32",
            config=config_used,
        )
    except Exception as exc:
        return {
            "error": "execution_unavailable",
            "reason": f"execution or measurement failed ({type(exc).__name__}: {exc})",
        }
    ratio = (
        baseline.median_ms / candidate_bench.median_ms
        if candidate_bench.median_ms and candidate_bench.median_ms > 0
        else None
    )
    return {
        "device": device,
        "strategy_used": strategy_used,
        "config_used": config_used,
        "weights": "regenerated with torch.manual_seed(0); the original weights were never stored",
        "timing": {
            "warmup": warmup,
            "reps": reps,
            "source": "FABLE defaults; the original warm-up count was not stored with the record",
        },
        "first_call_ms": first_call_ms,
        "correctness": correctness,
        "baseline_median_ms": baseline.median_ms,
        "candidate_median_ms": candidate_bench.median_ms,
        "ratio": ratio,
        "samples": {
            "baseline": len(baseline.samples_ms or []),
            "candidate": len(candidate_bench.samples_ms or []),
        },
    }


def reproduce(
    experiment_id: int,
    *,
    execute: bool = True,
    warmup: int | None = None,
    reps: int | None = None,
) -> dict:
    """Run the reproduction workflow for one stored experiment."""
    manifest = build_manifest(experiment_id)
    comparison = compare_environment(manifest)
    outcome, reason, missing = _preflight(manifest, comparison)
    result = {
        "schema": REPRODUCTION_SCHEMA,
        "generated_at": _now(),
        "fable_version": __version__,
        "experiment_id": int(experiment_id),
        "manifest": manifest,
        "environment": comparison,
        "outcome": outcome,
        "outcome_label": OUTCOME_LABELS.get(outcome or "", None),
        "reason": reason,
        "missing": missing,
        "executed": False,
        "execution": None,
        "original": {
            "baseline_median_ms": manifest["benchmark"].get("baseline_median_ms"),
            "candidate_median_ms": manifest["benchmark"].get("candidate_median_ms"),
            "ratio": manifest["benchmark"].get("ratio"),
            "reproduction_ready": manifest.get("reproduction_ready"),
        },
        "warnings": [],
    }
    if comparison["reproduction_class"] != "same_environment":
        result["warnings"].append(comparison["note"])
    if outcome is not None:
        return result
    if not execute:
        result["outcome"] = "not_attempted"
        result["outcome_label"] = OUTCOME_LABELS["not_attempted"]
        result["reason"] = "The environment is compatible but execution was not requested."
        return result

    execution = _execute(
        store_record(experiment_id),
        manifest,
        warmup=settings.autotune_warmup if warmup is None else int(warmup),
        reps=settings.autotune_reps if reps is None else int(reps),
    )
    if execution.get("error"):
        result["outcome"] = execution["error"]
        result["outcome_label"] = OUTCOME_LABELS.get(execution["error"])
        result["reason"] = execution.get("reason")
        return result

    result["executed"] = True
    result["execution"] = execution
    original_ratio = result["original"]["ratio"]
    new_ratio = execution.get("ratio")
    delta = None
    if isinstance(original_ratio, (int, float)) and original_ratio > 0 and isinstance(new_ratio, (int, float)):
        delta = (new_ratio - original_ratio) / original_ratio
    result["performance_delta_ratio"] = delta
    if not (execution.get("correctness") or {}).get("allclose"):
        result["outcome"] = "correctness_mismatch"
    elif delta is None:
        result["outcome"] = "reproduced_with_variation"
        result["warnings"].append("The original and reproduced ratios could not both be computed.")
    elif abs(delta) <= VARIATION_THRESHOLD:
        result["outcome"] = "reproduced"
    else:
        result["outcome"] = "reproduced_with_variation"
        result["warnings"].append(
            f"Ratio changed by {delta * 100:.1f}% (threshold {VARIATION_THRESHOLD * 100:.0f}%). "
            "The new measurement is reported; the original is unchanged."
        )
    result["outcome_label"] = OUTCOME_LABELS[result["outcome"]]
    return result


def store_record(experiment_id: int) -> dict:
    from fable import store

    record = store.get_experiment(experiment_id)
    if record is None:
        raise LookupError(f"no experiment {experiment_id} in the store")
    return record


def render_text(result: dict) -> str:
    lines = [
        f"FABLE reproduction - experiment {result['experiment_id']}",
        f"  outcome: {result['outcome_label'] or 'not classified'}",
    ]
    if result.get("reason"):
        lines.append(f"  reason: {result['reason']}")
    comparison = result["environment"]
    lines.append(f"  environment: {comparison['reproduction_class']}")
    if result["executed"]:
        execution = result["execution"]
        lines.append(
            f"  reproduced: baseline {execution['baseline_median_ms']:.4f} ms, "
            f"candidate {execution['candidate_median_ms']:.4f} ms, ratio {execution['ratio']:.3f}"
        )
        correctness = execution["correctness"]
        lines.append(
            f"  correctness: allclose={correctness['allclose']} "
            f"max_abs_error={correctness['max_abs_error']:.3g}"
        )
    else:
        original = result["original"]
        lines.append(
            f"  original: baseline {original['baseline_median_ms']} ms, "
            f"candidate {original['candidate_median_ms']} ms, ratio {original['ratio']}"
        )
    for warning in result.get("warnings") or []:
        lines.append(f"  warning: {warning}")
    return "\n".join(lines)
