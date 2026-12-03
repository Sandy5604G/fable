"""Phase 5: read-only research intelligence over the experiment store.

The Atlas derives everything from stored experiments, evidence, explanations
and predictions; it never writes and never becomes a second source of truth.
"""

from fable.research.atlas import atlas, overview, search
from fable.research.compare import compare
from fable.research.detail import detail, record
from fable.research.export import bundle, save, to_csv, to_json, to_markdown
from fable.research.failures import catalogue, categories_for, failure_record
from fable.research.hardware import knowledge
from fable.research.index import build_index, comparable, has_anomaly
from fable.research.insights import generate
from fable.research.patterns import discover
from fable.research.why import why

__all__ = [
    "atlas", "overview", "search", "compare", "detail", "record", "bundle",
    "save", "to_csv", "to_json", "to_markdown", "catalogue", "categories_for",
    "failure_record", "knowledge", "build_index", "comparable", "has_anomaly", "generate",
    "discover", "why",
]
