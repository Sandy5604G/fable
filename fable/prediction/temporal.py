"""Independent temporal classification for a prediction.

Phase 1 derives ``post_hoc`` as ``registered_at >= run_started_at`` when a
prediction is attached to an explanation record. Phase 4 needs a third outcome
for timestamps it cannot trust, so it classifies in one place and reuses the
Phase 1 boundary (equal timestamps count as post-hoc).
"""

from __future__ import annotations

from datetime import datetime

from fable.prediction.schema import TEMPORAL_CLASSES


def _parse(value) -> datetime | None:
    if not isinstance(value, str) or not value.strip():
        return None
    try:
        return datetime.fromisoformat(value)
    except ValueError:
        return None


def classify_temporal(registered_at, run_started_at) -> str:
    """Return ``pre_run``, ``post_hoc`` or ``timing_unverified``.

    Missing, unparsable or incomparably-zoned timestamps are unverified rather
    than guessed: a registration that cannot be ordered against the run cannot
    count as a pre-run prediction.
    """
    registered = _parse(registered_at)
    started = _parse(run_started_at)
    if registered is None or started is None:
        return "timing_unverified"
    try:
        ordered = registered < started
    except TypeError:
        return "timing_unverified"
    return "pre_run" if ordered else "post_hoc"


def is_valid_classification(value) -> bool:
    return value in TEMPORAL_CLASSES
