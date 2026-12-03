"""Evidence-labelled explanations for FABLE experiments.

Phase 1: the ``fable.explanation/1`` schema, its five record objects, a strict
validator, prediction hashing and the historical fixture builder.

Phase 3: the loader, facts, eight cause analyzers, deterministic classifier,
comparison/verdict engine and record assembly. ``explain_experiment`` is the
Phase 3 entry point; ``build_historical_explanation`` is kept as the Phase 1
fixture the contract tests pin.
"""

from fable.explanation.engine import explain_experiment
from fable.explanation.evidence_loader import LoadedExperiment, load_experiment
from fable.explanation.historical import build_historical_explanation
from fable.explanation.models import Cause, Evaluation, ExplanationRecord, Fact, Prediction
from fable.explanation.schema import MODEL_VERSION, SCHEMA_ID, rules_hash
from fable.explanation.validate import ExplanationError, validate_record

__all__ = [
    "SCHEMA_ID",
    "MODEL_VERSION",
    "rules_hash",
    "Fact",
    "Cause",
    "Prediction",
    "Evaluation",
    "ExplanationRecord",
    "ExplanationError",
    "validate_record",
    "build_historical_explanation",
    "explain_experiment",
    "load_experiment",
    "LoadedExperiment",
]
