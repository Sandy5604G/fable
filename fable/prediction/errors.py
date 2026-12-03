"""Errors raised by the prediction layer."""

from __future__ import annotations


class PredictionError(ValueError):
    """Raised when a registration or evaluation violates the Phase 4 contract."""

    def __init__(self, field: str, message: str):
        super().__init__(f"{field}: {message}")
        self.field = field
        self.message = message
