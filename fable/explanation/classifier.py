"""The one place where an evidence status is decided.

Analyzers propose; this module gates. The gates are the Phase 1 rules, not a
re-statement of them:

* ``verified``  every fact in ``schema.VERIFIED_REQUIREMENTS`` is measured or
  derived, from this run, cited by the cause; correctness passed; and the
  analyzer's own verification gate holds (some causes can never be verified in
  model v1, e.g. resource pressure without matched compiled metadata).
* ``inferred``  the cause cites an estimated fact and names its model.
* ``suspected`` a hypothesis, named missing evidence and a counter-test exist.
* ``unknown``   anything less; the missing evidence must be stated.

No wording can promote a cause: prose lives in ``claim``/``hypothesis``, while
status comes only from these checks.
"""

from __future__ import annotations

from fable.explanation.analyzers.base import Assessment
from fable.explanation.models import Cause
from fable.explanation.schema import VERIFIED_REQUIREMENTS
from fable.explanation.validate import ExplanationError

MEASURED_LABELS = ("measured", "derived")


def _evidence_complete(required: tuple[str, ...], evidence: list[str], facts: dict) -> bool:
    if any(key not in evidence for key in required):
        return False
    for key in required:
        fact = facts.get(key)
        if fact is None or fact.label not in MEASURED_LABELS or fact.same_run is not True:
            return False
    return True


def classify(assessment: Assessment, facts: dict, *, correctness_ok: bool | None) -> Cause:
    unknown = [key for key in assessment.evidence if key not in facts]
    if unknown:
        raise ExplanationError(
            "cause.evidence", f"{assessment.cause_id} cites unknown fact(s) {unknown}"
        )

    required = VERIFIED_REQUIREMENTS[assessment.cause_id]
    missing: list[str] = []
    verified = (
        assessment.allow_verified
        and correctness_ok is True
        and _evidence_complete(required, assessment.evidence, facts)
    )

    if verified:
        status = "verified"
        attribution = assessment.attribution or "not_isolated"
    elif (
        assessment.inferred_from is not None
        and assessment.inferred_from in assessment.evidence
        and assessment.inferred_from in facts
        and facts[assessment.inferred_from].label == "estimated"
    ):
        status = "inferred"
        attribution = assessment.attribution or "not_isolated"
    elif (
        assessment.suspected_when
        and assessment.hypothesis
        and assessment.missing_evidence
        and assessment.counter_test
    ):
        status = "suspected"
        attribution = assessment.attribution
    else:
        missing = list(assessment.missing_evidence)
        if not missing and correctness_ok is False:
            # All facts were present; only the correctness gate stopped promotion.
            missing = ["a passing correctness result for this run"]
        if not missing:
            raise ExplanationError(
                "cause.missing_evidence",
                f"{assessment.cause_id} on {assessment.subject_path} has no status and names no missing evidence",
            )
        status = "unknown"
        attribution = assessment.attribution

    missing_evidence = (
        missing if status == "unknown" else list(assessment.missing_evidence)
    )
    return Cause(
        cause_id=assessment.cause_id,
        title=assessment.title,
        claim=assessment.claim,
        status=status,
        subject_path=assessment.subject_path,
        evidence=list(assessment.evidence),
        calculation=assessment.calculation,
        source=assessment.source,
        limitations=list(assessment.limitations),
        attribution=attribution,
        hypothesis=assessment.hypothesis,
        missing_evidence=missing_evidence,
        counter_test=dict(assessment.counter_test) if assessment.counter_test else None,
    )
