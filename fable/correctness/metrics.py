"""Numerical comparison utilities.

Tolerance-based equivalence is reported separately from exact equality. FABLE
never claims bitwise identity unless every element is exactly equal.
"""

from __future__ import annotations

import math

import torch

from fable.config import settings


def _tolerance(dtype: str, rtol: float | None, atol: float | None) -> tuple[float, float]:
    name = str(dtype).replace("torch.", "")
    defaults = settings.tolerance.get(name, settings.tolerance["float32"])
    return (defaults["rtol"] if rtol is None else rtol, defaults["atol"] if atol is None else atol)


def compare_tensors(
    reference: torch.Tensor,
    candidate: torch.Tensor,
    *,
    rtol: float | None = None,
    atol: float | None = None,
) -> dict:
    if reference.shape != candidate.shape:
        raise ValueError(f"Shape mismatch: reference {tuple(reference.shape)} vs candidate {tuple(candidate.shape)}")

    ref = reference.detach().to(torch.float64)
    cand = candidate.detach().to(torch.float64)
    diff = (cand - ref).abs()
    denom = ref.abs().clamp_min(1e-12)
    rel = diff / denom

    ref_finite = torch.isfinite(ref)
    cand_finite = torch.isfinite(cand)
    nan_count = int(torch.isnan(cand).sum().item()) + int(torch.isnan(ref).sum().item())
    inf_count = int(torch.isinf(cand).sum().item()) + int(torch.isinf(ref).sum().item())

    rtol_v, atol_v = _tolerance(str(reference.dtype), rtol, atol)
    close_mask = diff <= (atol_v + rtol_v * ref.abs())
    close_mask = close_mask & torch.isfinite(diff)

    max_abs = float(diff.max().item()) if diff.numel() else 0.0
    mean_abs = float(diff.mean().item()) if diff.numel() else 0.0
    rmse = float(torch.sqrt((diff**2).mean()).item()) if diff.numel() else 0.0
    max_rel = float(rel[ref_finite & (ref.abs() > 1e-8)].max().item()) if bool((ref_finite & (ref.abs() > 1e-8)).any()) else 0.0
    mean_rel = float(rel[ref_finite & (ref.abs() > 1e-8)].mean().item()) if bool((ref_finite & (ref.abs() > 1e-8)).any()) else 0.0

    flat_ref = ref.reshape(-1)
    flat_cand = cand.reshape(-1)
    norm_ref = torch.linalg.vector_norm(flat_ref)
    norm_cand = torch.linalg.vector_norm(flat_cand)
    if float(norm_ref) > 0 and float(norm_cand) > 0:
        cosine = float(torch.dot(flat_ref, flat_cand).item() / (float(norm_ref) * float(norm_cand)))
    else:
        cosine = None

    exact = bool(torch.equal(reference, candidate))
    allclose = bool(close_mask.all().item()) and nan_count == 0 and inf_count == 0

    return {
        "shape": list(reference.shape),
        "dtype": str(reference.dtype).replace("torch.", ""),
        "numel": int(reference.numel()),
        "exact_equal": exact,
        "allclose": allclose,
        "rtol": rtol_v,
        "atol": atol_v,
        "max_abs_error": max_abs,
        "mean_abs_error": mean_abs,
        "rmse": rmse,
        "max_rel_error": max_rel,
        "mean_rel_error": mean_rel,
        "cosine_similarity": cosine,
        "mismatched_elements": int((~close_mask).sum().item()),
        "nan_count": nan_count,
        "inf_count": inf_count,
        "reference_finite": bool(ref_finite.all().item()),
        "candidate_finite": bool(cand_finite.all().item()),
    }


def assert_close(reference: torch.Tensor, candidate: torch.Tensor, require_exact: bool = False) -> dict:
    metrics = compare_tensors(reference, candidate)
    if require_exact and not metrics["exact_equal"]:
        raise AssertionError(f"Exact equality required but max absolute error is {metrics['max_abs_error']:.3e}")
    if not metrics["allclose"]:
        raise AssertionError(
            "Numerical verification failed: "
            f"max_abs={metrics['max_abs_error']:.3e}, max_rel={metrics['max_rel_error']:.3e}, "
            f"mismatched={metrics['mismatched_elements']}/{metrics['numel']}"
        )
    return metrics


def aggregate(metrics_list: list[dict]) -> dict:
    """Aggregate correctness results across tests (worst-case error, pass rate)."""
    if not metrics_list:
        return {}
    return {
        "cases": len(metrics_list),
        "passed": sum(1 for m in metrics_list if m["allclose"]),
        "failed": sum(1 for m in metrics_list if not m["allclose"]),
        "exact_equal_cases": sum(1 for m in metrics_list if m["exact_equal"]),
        "worst_max_abs_error": max(m["max_abs_error"] for m in metrics_list),
        "worst_max_rel_error": max(m["max_rel_error"] for m in metrics_list),
        "min_cosine_similarity": min(
            (m["cosine_similarity"] for m in metrics_list if m["cosine_similarity"] is not None),
            default=None,
        ),
    }


def relative_error_percent(reference: torch.Tensor, candidate: torch.Tensor) -> float:
    ref = reference.detach().to(torch.float64)
    cand = candidate.detach().to(torch.float64)
    denominator = torch.linalg.vector_norm(ref)
    if float(denominator) == 0:
        return 0.0 if float(torch.linalg.vector_norm(cand)) == 0 else math.inf
    return float((torch.linalg.vector_norm(cand - ref) / denominator * 100).item())
