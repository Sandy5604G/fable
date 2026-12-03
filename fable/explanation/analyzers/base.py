"""Shared pieces for the eight cause analyzers.

An analyzer answers one question about one execution path using only facts the
loader produced. It returns an :class:`Assessment` — a proposal — and the
classifier decides the final evidence status. Analyzers never emit a status
themselves, so the gates live in exactly one place.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from fable.explanation.evidence_loader import LoadedExperiment
from fable.explanation.models import Fact


@dataclass(frozen=True)
class Assessment:
    cause_id: str
    title: str
    claim: str
    subject_path: str
    evidence: list[str] = field(default_factory=list)
    calculation: str | None = None
    source: str | None = None
    limitations: list[str] = field(default_factory=list)
    hypothesis: str | None = None
    missing_evidence: list[str] = field(default_factory=list)
    counter_test: dict | None = None
    attribution: str | None = None
    allow_verified: bool = False
    inferred_from: str | None = None
    suspected_when: bool = False


@dataclass(frozen=True)
class AnalysisContext:
    loaded: LoadedExperiment
    facts: dict[str, Fact]

    def value(self, key: str):
        fact = self.facts.get(key)
        return fact.value if fact is not None else None

    def label(self, key: str) -> str | None:
        fact = self.facts.get(key)
        return fact.label if fact is not None else None

    def present(self, *keys: str) -> bool:
        """True when every key holds a measured or derived value from this run."""
        return all(
            self.facts.get(key) is not None
            and self.facts[key].label in ("measured", "derived")
            and self.facts[key].same_run
            for key in keys
        )

    @property
    def path(self):
        return self.loaded.paths.get(self.loaded.primary_path)
