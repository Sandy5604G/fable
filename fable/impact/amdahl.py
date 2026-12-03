"""Amdahl's Law, with its inputs stated rather than assumed.

The optimized fraction ``p`` is the one input FABLE cannot measure for an
arbitrary deployment, so the analyzer refuses to run without it. The result is
labelled ``estimated`` and ``theoretical``: it answers "what would this kernel
speedup buy if p held", not "what did a deployment observe".
"""

from __future__ import annotations

import math

from fable.explanation.schema import is_finite_number
from fable.impact.evidence import facts
from fable.impact.model import ImpactError, impact_result
from fable.impact.schema import AMDAHL_ASSUMPTIONS, FORMULAS, MODEL_VERSIONS

DEFAULT_FRACTIONS = (0.01, 0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0)


def overall_speedup(optimized_fraction: float, kernel_speedup: float) -> float:
    """Return ``1 / ((1 - p) + p / s)`` after validating both inputs."""
    if not is_finite_number(optimized_fraction) or not 0 <= optimized_fraction <= 1:
        raise ImpactError("optimized_fraction", "must be a finite number between 0 and 1")
    if not is_finite_number(kernel_speedup) or kernel_speedup <= 0:
        raise ImpactError("kernel_speedup", "must be a positive finite number")
    denominator = (1 - optimized_fraction) + optimized_fraction / kernel_speedup
    return 1 / denominator


def _resolution(*, experiment_id, strategy, kernel_speedup) -> tuple[float, dict, list, list]:
    if experiment_id is not None and kernel_speedup is not None:
        raise ImpactError("kernel_speedup", "name either an experiment or a speedup, not both")
    if experiment_id is None and kernel_speedup is None:
        raise ImpactError("kernel_speedup", "an experiment or a measured speedup is required")
    if experiment_id is not None:
        measured = facts(int(experiment_id), strategy)
        return (
            measured["ratio"],
            measured["source_measurements"],
            [int(experiment_id)],
            list(measured["limitations"]),
        )
    if not is_finite_number(kernel_speedup) or kernel_speedup <= 0:
        raise ImpactError("kernel_speedup", "must be a positive finite number")
    return (
        float(kernel_speedup),
        {"kernel_speedup": {"field": "caller-supplied", "label": "hypothetical"}},
        [],
        ["the kernel speedup was supplied by the caller; it is not traced to a stored run"],
    )


def analyze(
    *,
    optimized_fraction: float | None = None,
    experiment_id: int | None = None,
    strategy: str | None = None,
    kernel_speedup: float | None = None,
    fractions=None,
) -> dict:
    """Theoretical overall speedup for one optimized fraction and sensitivity."""
    if optimized_fraction is None:
        raise ImpactError(
            "optimized_fraction",
            "the fraction of total time spent in this kernel is required; it is not "
            "inferred from the experiment and is not assumed on the caller's behalf",
        )
    speedup, measurements, sources, limitations = _resolution(
        experiment_id=experiment_id, strategy=strategy, kernel_speedup=kernel_speedup
    )
    overall = overall_speedup(optimized_fraction, speedup)

    sweep = list(fractions) if fractions is not None else list(DEFAULT_FRACTIONS)
    if optimized_fraction not in sweep:
        sweep.append(optimized_fraction)
    sensitivity = []
    for fraction in sorted({float(f) for f in sweep}):
        point = overall_speedup(fraction, speedup)
        sensitivity.append(
            {
                "optimized_fraction": fraction,
                "overall_speedup": point,
                "improvement_pct": (point - 1) * 100,
            }
        )

    return impact_result(
        kind="amdahl",
        category="estimated",
        model_version=MODEL_VERSIONS["amdahl"],
        source_experiment_ids=sources,
        measurements={**measurements, "kernel_speedup": speedup},
        assumptions={
            "optimized_fraction": optimized_fraction,
            "label": "theoretical",
            "list": list(AMDAHL_ASSUMPTIONS),
        },
        result={
            "kernel_speedup": speedup,
            "optimized_fraction": optimized_fraction,
            "overall_speedup": overall,
            "overall_improvement_pct": (overall - 1) * 100,
            "sensitivity": sensitivity,
            "formula": FORMULAS["amdahl_overall_speedup"],
        },
        unit="ratio",
        limitations=limitations
        + [
            "the result is theoretical: it assumes the optimized fraction is unchanged "
            "before and after the kernel change",
        ],
    )
