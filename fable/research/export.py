"""Research exports that keep provenance and evidence labels attached.

JSON carries the full bundle. CSV is one row per experiment for external
analysis. Markdown is a readable summary. All three name the schema versions
and quality exclusions they were produced from.
"""

from __future__ import annotations

import csv
import io
import json
from datetime import datetime, timezone
from pathlib import Path

from fable.benchmark.evidence import EVIDENCE_SCHEMA
from fable.config import settings
from fable.explanation.schema import SCHEMA_ID as EXPLANATION_SCHEMA
from fable.prediction.schema import EVALUATION_SCHEMA, METRICS_SCHEMA, PREDICTION_SCHEMA
from fable.research.compare import COMPARISON_SCHEMA
from fable.research.detail import DETAIL_SCHEMA
from fable.research.failures import FAILURES_SCHEMA
from fable.research.hardware import HARDWARE_SCHEMA
from fable.research.index import ATLAS_SCHEMA

EXPORT_SCHEMA = "fable.research.export/1"
PATTERNS_SCHEMA = "fable.research.patterns/1"
INSIGHTS_SCHEMA = "fable.research.insights/1"
CSV_COLUMNS = (
    "experiment_id", "created_at", "kernel", "m", "k", "h", "n", "dtype",
    "strategy", "baseline_median_ms", "candidate_median_ms", "ratio", "samples_n",
    "correctness_status", "quality_flags", "explanation_verdict", "prediction_methods",
    "evidence_rows", "labels_json",
)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def provenance() -> dict:
    return {
        "atlas": ATLAS_SCHEMA,
        "detail": DETAIL_SCHEMA,
        "comparison": COMPARISON_SCHEMA,
        "failures": FAILURES_SCHEMA,
        "patterns": PATTERNS_SCHEMA,
        "hardware": HARDWARE_SCHEMA,
        "insights": INSIGHTS_SCHEMA,
        "evidence": EVIDENCE_SCHEMA,
        "explanation": EXPLANATION_SCHEMA,
        "prediction": PREDICTION_SCHEMA,
        "prediction_evaluation": EVALUATION_SCHEMA,
        "prediction_metrics": METRICS_SCHEMA,
    }


def bundle(entries: list[dict], *, patterns: dict | None = None,
           hardware: dict | None = None, insights_report: dict | None = None,
           failures: dict | None = None, generated_at: str | None = None) -> dict:
    from fable.research.failures import catalogue
    from fable.research.hardware import knowledge
    from fable.research.insights import generate
    from fable.research.patterns import discover

    patterns = patterns or discover(entries)
    hardware = hardware or knowledge(entries)
    insights_report = insights_report or generate(entries, patterns, hardware)
    failures = failures or catalogue(entries)
    return {
        "schema": EXPORT_SCHEMA,
        "generated_at": generated_at or _now(),
        "source": "fable store (read-only)",
        "store_path": str(settings.data_dir / "fable.db"),
        "experiment_ids": [entry["experiment_id"] for entry in entries],
        "counts": {
            "experiments": len(entries),
            "failures": failures["n"],
            "patterns": patterns["n_patterns"],
            "insights": insights_report["n"],
        },
        "provenance": provenance(),
        "entries": entries,
        "failures": failures,
        "patterns": patterns,
        "hardware": hardware,
        "insights": insights_report,
    }


def to_json(payload: dict) -> str:
    return json.dumps(payload, indent=2, sort_keys=True, default=str)


def to_csv(entries: list[dict]) -> str:
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=CSV_COLUMNS, lineterminator="\n")
    writer.writeheader()
    for entry in sorted(entries, key=lambda item: item["experiment_id"]):
        performance = entry.get("performance") or {}
        dims = entry.get("dims") or {}
        writer.writerow(
            {
                "experiment_id": entry["experiment_id"],
                "created_at": entry["created_at"],
                "kernel": entry.get("kernel"),
                "m": dims.get("M"),
                "k": dims.get("K"),
                "h": dims.get("H"),
                "n": dims.get("N"),
                "dtype": entry.get("dtype"),
                "strategy": performance.get("candidate_strategy"),
                "baseline_median_ms": performance.get("baseline_median_ms"),
                "candidate_median_ms": performance.get("candidate_median_ms"),
                "ratio": performance.get("ratio"),
                "samples_n": performance.get("samples_n"),
                "correctness_status": (entry.get("correctness") or {}).get("status"),
                "quality_flags": ";".join(entry.get("flag_codes") or []),
                "explanation_verdict": (entry.get("explanation") or {}).get("verdict"),
                "prediction_methods": ";".join(
                    sorted({p.get("method") for p in entry.get("predictions") or [] if p.get("method")})
                ),
                "evidence_rows": entry.get("evidence_rows"),
                "labels_json": json.dumps(entry.get("labels") or {}, sort_keys=True),
            }
        )
    return buffer.getvalue()


def to_markdown(report: dict) -> str:
    lines = [
        "# FABLE Research Report",
        "",
        f"- Schema: `{report['schema']}`",
        f"- Generated: {report['generated_at']}",
        f"- Source: {report['source']}",
        f"- Experiments: {report['counts']['experiments']}",
        "",
        "## Provenance",
        "",
    ]
    for name, schema in sorted(report["provenance"].items()):
        lines.append(f"- {name}: `{schema}`")
    lines += [
        "",
        "## Experiments",
        "",
        "| id | kernel | dims | dtype | strategy | ratio | correctness | flags | explanation |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for entry in sorted(report["entries"], key=lambda item: item["experiment_id"]):
        performance = entry.get("performance") or {}
        dims = entry.get("dims") or {}
        ratio = performance.get("ratio")
        lines.append(
            "| {id} | {kernel} | {dims} | {dtype} | {strategy} | {ratio} | {correctness} | {flags} | {verdict} |".format(
                id=entry["experiment_id"],
                kernel=entry.get("kernel"),
                dims="x".join(str(dims.get(axis)) for axis in ("M", "K", "H", "N")),
                dtype=entry.get("dtype"),
                strategy=performance.get("candidate_strategy"),
                ratio=f"{ratio:.3f}" if isinstance(ratio, (int, float)) else "unavailable",
                correctness=(entry.get("correctness") or {}).get("status"),
                flags=", ".join(entry.get("flag_codes") or []) or "none",
                verdict=(entry.get("explanation") or {}).get("verdict") or "unavailable",
            )
        )
    lines += ["", "## Failure Library", ""]
    if report["failures"]["records"]:
        lines += ["| id | categories | counter-test executed |", "|---|---|---|"]
        for record in sorted(report["failures"]["records"], key=lambda item: item["experiment_id"]):
            lines.append(
                f"| {record['experiment_id']} | {', '.join(record['categories'])} | "
                f"{record['counter_test_executed']} |"
            )
    else:
        lines.append("No failure records.")
    lines += ["", "## Patterns", ""]
    for pattern in report["patterns"]["patterns"]:
        lines.append(
            f"- **{pattern['pattern_id']}** — {pattern['question']} "
            f"(n={pattern['n']}, status={pattern['status']}). {pattern['confidence']}"
        )
    lines += ["", "## Insights", ""]
    for insight in report["insights"]["insights"]:
        lines.append(
            f"- `{insight['insight_id']}` {insight['research_question']} "
            f"(n={insight['sample_count']}, experiments={insight['supporting_experiment_ids']}). "
            f"{insight['confidence']}"
        )
    lines += [
        "",
        "## Exclusions",
        "",
        "Baseline-suspect experiments are labelled and excluded from default aggregates; "
        "missing measurements are reported as unavailable, never filled in.",
        "",
    ]
    return "\n".join(lines)


def save(path: str | Path, content: str) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(content, encoding="utf-8")
    return target
