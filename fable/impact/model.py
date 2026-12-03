"""The impact evidence envelope shared by every Phase 6 calculation.

One builder makes the five evidence categories enforceable in one place: a
result cannot be stored without a category, its source experiment ids, its
measurement references, the model version and its stated assumptions.
"""

from __future__ import annotations

from datetime import datetime, timezone

from fable.explanation.schema import canonical_json, sha256_hex
from fable.impact.schema import EVIDENCE_CATEGORIES, IMPACT_SCHEMA


class ImpactError(ValueError):
    """A request the impact layer refuses rather than guessing an input."""

    def __init__(self, field: str, message: str):
        super().__init__(f"{field}: {message}")
        self.field = field
        self.message = message


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def impact_id(kind: str, source_experiment_ids, measurements, assumptions, result) -> str:
    key = canonical_json(
        {
            "kind": kind,
            "sources": sorted(int(i) for i in source_experiment_ids),
            "measurements": measurements,
            "assumptions": assumptions,
            "result": result,
        }
    )
    return sha256_hex(key)[:16]


def impact_result(
    *,
    kind: str,
    category: str,
    model_version: str,
    result: dict,
    unit: str | None = None,
    source_experiment_ids=(),
    measurements: dict | None = None,
    assumptions: dict | None = None,
    limitations: list[str] | None = None,
    generated_at: str | None = None,
) -> dict:
    if category not in EVIDENCE_CATEGORIES:
        raise ImpactError("category", f"must be one of {list(EVIDENCE_CATEGORIES)}")
    if not isinstance(result, dict):
        raise ImpactError("result", "must be an object so every number keeps its name")
    sources = sorted({int(i) for i in source_experiment_ids})
    envelope = {
        "schema": IMPACT_SCHEMA,
        "impact_id": impact_id(kind, sources, measurements or {}, assumptions or {}, result),
        "kind": kind,
        "evidence_category": category,
        "model_version": model_version,
        "source_experiment_ids": sources,
        "source_measurements": dict(measurements or {}),
        "assumptions": dict(assumptions or {}),
        "result": result,
        "unit": unit,
        "limitations": list(limitations or []),
        "generated_at": generated_at or _now(),
    }
    return envelope
