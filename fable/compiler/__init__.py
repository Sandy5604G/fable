"""FABLE compiler: IR -> pattern -> fusion plan -> kernel -> execution."""

from fable.compiler.executor import CandidateExecutor, ExecutionOutcome, resolve_parameter
from fable.compiler.fusion import CompilePlan, build_plan, build_execution_graphs
from fable.compiler.patterns import (
    PATTERN_CATALOG,
    FusionCandidate,
    PatternReport,
    detect_patterns,
    transformer_support,
)

__all__ = [
    "CandidateExecutor",
    "ExecutionOutcome",
    "resolve_parameter",
    "CompilePlan",
    "build_plan",
    "build_execution_graphs",
    "FusionCandidate",
    "PatternReport",
    "detect_patterns",
    "PATTERN_CATALOG",
    "transformer_support",
]
