"""Recorded measured results, shared by the dashboard chat and the report.

The four rows are the configurations reported in Table 13 of the capstone
report. They are kept in a file rather than derived from the store because two
of them - the single-kernel strategy at M=8 and the benchmark-path run at
M=512 - were measured by a command that did not persist a row. Keeping the
record in one place means the dashboard and the report cannot drift apart.

This module reports latency only. It does not compute profit, cost or energy,
because the toolkit does not measure them.
"""

from __future__ import annotations

import json
from pathlib import Path

from fable.config import settings

_PATH = settings.data_dir / "measured_results.json"


def _path() -> Path:
    return _PATH


def load() -> dict:
    path = _path()
    if not path.exists():
        return {"schema": "fable.measured_results/1", "rows": [], "note": ""}
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def table() -> dict:
    record = load()
    rows = []
    for row in record.get("rows", []):
        rows.append(
            [
                row.get("run", "-"),
                row.get("shape", "-"),
                row.get("strategy", "-"),
                f"{row['baseline_ms']:.4f}",
                f"{row['fused_ms']:.4f}",
                f"{row['ratio']:.2f}x",
            ]
        )
    return {
        "columns": ["Run", "Shape (MxKxHxN)", "Strategy", "PyTorch (ms)", "Fused (ms)", "Ratio"],
        "rows": rows,
        "note": record.get("note", ""),
        "updated": record.get("updated", ""),
    }


def summary() -> str:
    """One sentence that states the shape of the result without softening it."""
    record = load()
    rows = record.get("rows") or []
    if not rows:
        return "No measured results are recorded on this machine."
    ratios = [row.get("ratio") for row in rows if row.get("ratio") is not None]
    if not ratios:
        return "The recorded runs carry no ratio."
    best = max(ratios)
    worst = min(ratios)
    wins = [row for row in rows if (row.get("ratio") or 0) >= 1.0]
    verdict = (
        "parity at M=8 and a loss at M=512"
        if best < 1.02 and len(wins) == 0
        else "mixed, with at least one configuration at or above parity"
    )
    return (
        f"Best recorded ratio {best:.2f}x, worst {worst:.2f}x: {verdict}. "
        "A ratio below 1.00 means the fused path was slower than PyTorch."
    )
