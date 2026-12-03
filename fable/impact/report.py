"""Impact reports that keep assumptions next to the numbers they support.

Each section repeats the inputs a reader needs to recompute the result: the
source measurements, the model version, the assumptions and the limitations.
JSON keeps the full structure, CSV is one row per impact, Markdown is readable.
"""

from __future__ import annotations

import csv
import io
import json
from datetime import datetime, timezone
from pathlib import Path

from fable.impact.schema import IMPACT_SCHEMA, MODEL_VERSIONS, REPORT_SCHEMA

CSV_COLUMNS = (
    "impact_id", "kind", "evidence_category", "model_version", "source_experiment_ids",
    "unit", "result_json", "assumptions_json", "limitations_json",
)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def build(impacts, *, generated_at: str | None = None, notes=None) -> dict:
    impacts = list(impacts)
    for item in impacts:
        if item.get("schema") != IMPACT_SCHEMA:
            raise ValueError(f"not an impact result: {item.get('schema')!r}")
    categories = {}
    for item in impacts:
        categories[item["evidence_category"]] = categories.get(item["evidence_category"], 0) + 1
    return {
        "schema": REPORT_SCHEMA,
        "generated_at": generated_at or _now(),
        "result_schema": IMPACT_SCHEMA,
        "model_versions": dict(MODEL_VERSIONS),
        "impact_ids": [item["impact_id"] for item in impacts],
        "source_experiment_ids": sorted(
            {experiment_id for item in impacts for experiment_id in item["source_experiment_ids"]}
        ),
        "counts": {"impacts": len(impacts), "by_evidence_category": categories},
        "notes": list(notes or []),
        "impacts": impacts,
    }


def to_json(report: dict) -> str:
    return json.dumps(report, indent=2, sort_keys=True, default=str)


def to_csv(report: dict) -> str:
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=CSV_COLUMNS, lineterminator="\n")
    writer.writeheader()
    for item in report["impacts"]:
        writer.writerow(
            {
                "impact_id": item["impact_id"],
                "kind": item["kind"],
                "evidence_category": item["evidence_category"],
                "model_version": item["model_version"],
                "source_experiment_ids": ";".join(str(i) for i in item["source_experiment_ids"]),
                "unit": item.get("unit"),
                "result_json": json.dumps(item["result"], sort_keys=True),
                "assumptions_json": json.dumps(item["assumptions"], sort_keys=True),
                "limitations_json": json.dumps(item["limitations"], sort_keys=True),
            }
        )
    return buffer.getvalue()


def to_markdown(report: dict) -> str:
    lines = [
        "# FABLE Impact Report",
        "",
        f"- Schema: `{report['schema']}` (results `{report['result_schema']}`)",
        f"- Generated: {report['generated_at']}",
        f"- Impacts: {report['counts']['impacts']}",
        f"- Source experiments: {report['source_experiment_ids'] or 'none'}",
        "",
        "## Evidence categories",
        "",
    ]
    for category, count in sorted(report["counts"]["by_evidence_category"].items()):
        lines.append(f"- {category}: {count}")
    lines += ["", "## Model versions", ""]
    for name, version in sorted(report["model_versions"].items()):
        lines.append(f"- {name}: `{version}`")
    lines += [
        "",
        "## Impacts",
        "",
        "| impact | kind | category | sources | unit |",
        "|---|---|---|---|---|",
    ]
    for item in report["impacts"]:
        lines.append(
            f"| `{item['impact_id']}` | {item['kind']} | {item['evidence_category']} | "
            f"{', '.join(str(i) for i in item['source_experiment_ids']) or 'none'} | "
            f"{item.get('unit') or ''} |"
        )
    for item in report["impacts"]:
        lines += [
            "",
            f"### {item['kind']} `{item['impact_id']}`",
            "",
            f"- Evidence category: **{item['evidence_category']}**",
            f"- Model: `{item['model_version']}`",
            "",
            "```json",
            json.dumps(
                {
                    "result": item["result"],
                    "source_measurements": item["source_measurements"],
                    "assumptions": item["assumptions"],
                },
                indent=2,
                sort_keys=True,
                default=str,
            ),
            "```",
        ]
        if item["limitations"]:
            lines += ["", "Limitations:", ""]
            lines += [f"- {limitation}" for limitation in item["limitations"]]
    if report["notes"]:
        lines += ["", "## Notes", ""]
        lines += [f"- {note}" for note in report["notes"]]
    lines.append("")
    return "\n".join(lines)


def save(path: str | Path, content: str) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(content, encoding="utf-8")
    return target
