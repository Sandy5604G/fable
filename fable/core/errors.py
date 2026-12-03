"""Exception hierarchy used across FABLE."""

from __future__ import annotations


class FableError(Exception):
    """Base error for all framework-level failures."""


class UnsupportedPatternError(FableError):
    """Raised when no implemented kernel can execute a matched pattern."""


class CaptureError(FableError):
    """Raised when a model cannot be converted into a FABLE graph."""


class CompilationError(FableError):
    """Raised when Triton compilation fails for a candidate configuration."""


class CorrectnessError(FableError):
    """Raised when an optimized kernel fails numerical verification."""

    def __init__(self, message: str, metrics: dict | None = None):
        super().__init__(message)
        self.metrics = metrics or {}


class BackendUnavailableError(FableError):
    """Raised when CUDA/Triton are required but unavailable."""
