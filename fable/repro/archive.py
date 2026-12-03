"""Portable archives of stored experiments, predictions and evaluations.

An archive is a zip file with one ``archive.json`` entry describing the format,
schema versions and a SHA-256 for every member, plus one JSON entry per record.
Export never mutates the store. Import validates the whole archive before the
first write, refuses to overwrite existing ids, and tags every imported row
``origin='imported'`` so it can never be mistaken for a local measurement.
"""

from __future__ import annotations

import hashlib
import json
import zipfile
from datetime import datetime, timezone
from pathlib import Path

from fable import __version__, store
from fable.repro.manifest import build_manifest

ARCHIVE_SCHEMA = "fable.repro.archive/1"
EXPERIMENT_SCHEMA = "fable.repro.experiment/1"
PREDICTION_SCHEMA = "fable.repro.prediction/1"
IMPORT_SCHEMA = "fable.repro.import/1"
EXPORT_SCHEMA = "fable.repro.export/1"

SUPPORTED_SCHEMA_VERSIONS = tuple(range(1, store.SCHEMA_VERSION + 1))


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _canonical(payload) -> bytes:
    return json.dumps(payload, sort_keys=True, indent=2, ensure_ascii=False, default=str).encode("utf-8")


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _prediction_member_name(prediction_id: str) -> str:
    return f"predictions/{_sha256(prediction_id.encode('utf-8'))[:16]}.json"


def export_archive(
    path: Path | str,
    *,
    experiment_ids: list[int] | None = None,
    overwrite: bool = False,
) -> dict:
    """Write an archive of the selected experiments and return its manifest."""
    path = Path(path)
    if path.exists() and not overwrite:
        raise FileExistsError(f"Refusing to overwrite an existing archive: {path}")
    ids = [int(value) for value in experiment_ids] if experiment_ids else [
        int(row["id"]) for row in store.list_experiments(limit=1_000_000)
    ]
    if not ids:
        raise ValueError("The store has no experiments to export.")
    if len(set(ids)) != len(ids):
        raise ValueError("Duplicate experiment ids were requested for export.")

    members: dict[str, bytes] = {}
    imported: list[int] = []
    evidence_count = 0
    for experiment_id in ids:
        row = store.get_experiment(experiment_id)
        if row is None:
            raise LookupError(f"no experiment {experiment_id} in the store")
        if (row.get("origin") or "local") == "imported":
            imported.append(experiment_id)
        evidence_count += len(row.get("evidence") or [])
        manifest = build_manifest(experiment_id)
        members[f"experiments/{experiment_id:06d}.json"] = _canonical(
            {"schema": EXPERIMENT_SCHEMA, "experiment": row, "manifest": manifest}
        )

    ids_set = set(ids)
    evaluations = [
        evaluation
        for evaluation in store.list_evaluations(limit=1_000_000)
        if evaluation and evaluation.get("experiment_id") in ids_set
    ]
    skipped_predictions: list[str] = []
    for evaluation in evaluations:
        prediction_id = evaluation.get("prediction_id")
        prediction = store.get_prediction(prediction_id) if prediction_id else None
        if prediction is None:
            raise ValueError(
                f"evaluation {evaluation.get('evaluation_id')} references a prediction "
                f"({prediction_id}) that is not stored; refusing to export an inconsistent archive."
            )
        member = _prediction_member_name(prediction_id)
        if member in members:
            skipped_predictions.append(prediction_id)
            continue
        members[member] = _canonical(
            {
                "schema": PREDICTION_SCHEMA,
                "prediction": {
                    "prediction_id": prediction["prediction_id"],
                    "target_key": prediction["target_key"],
                    "registered_at": prediction["registered_at"],
                    "created_at": prediction["created_at"],
                    "origin": prediction.get("origin"),
                    "registration": prediction["registration"],
                },
                "evaluation": evaluation,
            }
        )

    integrity = store.integrity_report()
    archive_meta = {
        "schema": ARCHIVE_SCHEMA,
        "created_at": _now(),
        "fable_version": __version__,
        "source": {
            "installation_id": _installation_id(),
            "store_path": integrity["path"],
            "store_integrity": integrity["integrity"],
            "schema_versions": integrity["schema_versions"],
        },
        "schema_versions": integrity["schema_versions"],
        "experiment_ids": ids,
        "counts": {
            "experiments": len(ids),
            "evidence_rows": evidence_count,
            "predictions": len(members) - len(ids),
            "evaluations": len(evaluations),
        },
        "imported_records": imported,
        "members": {name: _sha256(data) for name, data in members.items()},
        "notes": [
            "Predictions are exported only when an evaluation links them to an exported experiment.",
            "Imported records keep their original ids, timestamps and quality flags.",
        ],
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_DEFLATED) as bundle:
        bundle.writestr("archive.json", _canonical(archive_meta))
        for name, data in members.items():
            bundle.writestr(name, data)
    tmp.replace(path)
    return {
        "schema": EXPORT_SCHEMA,
        "path": str(path),
        "sha256": _file_sha256(path),
        "created_at": archive_meta["created_at"],
        "experiment_ids": ids,
        "counts": archive_meta["counts"],
        "imported_records": imported,
        "skipped_predictions": skipped_predictions,
        "schema_versions": archive_meta["schema_versions"],
    }


def _installation_id() -> str | None:
    from fable.core.identity import installation_identity

    try:
        return installation_identity().get("installation_id")
    except Exception:
        return None


def _load_archive(path: Path) -> tuple[dict, dict[str, bytes]]:
    path = Path(path)
    if not path.exists():
        raise ValueError(f"Archive does not exist: {path}")
    if not zipfile.is_zipfile(path):
        raise ValueError(f"Not a zip archive: {path}")
    try:
        with zipfile.ZipFile(path) as bundle:
            names = bundle.namelist()
            if "archive.json" not in names:
                raise ValueError("Archive has no archive.json entry.")
            try:
                meta = json.loads(bundle.read("archive.json").decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                raise ValueError(f"archive.json is not valid JSON: {exc}") from exc
            members = {name: bundle.read(name) for name in names if name != "archive.json"}
    except zipfile.BadZipFile as exc:
        raise ValueError(f"Archive is not a readable zip: {exc}") from exc
    if not isinstance(meta, dict) or meta.get("schema") != ARCHIVE_SCHEMA:
        raise ValueError(f"Unsupported archive schema: {meta.get('schema') if isinstance(meta, dict) else None}")
    versions = meta.get("schema_versions")
    if not isinstance(versions, list) or not versions or not all(isinstance(v, int) for v in versions):
        raise ValueError("Archive does not declare its store schema versions.")
    unsupported = [v for v in versions if v > store.SCHEMA_VERSION]
    if unsupported:
        raise ValueError(
            f"Archive needs store schema {unsupported}; this installation supports up to "
            f"schema {store.SCHEMA_VERSION}."
        )
    listed = meta.get("members")
    if not isinstance(listed, dict):
        raise ValueError("Archive has no member hash list.")
    missing = sorted(set(listed) - set(members))
    extra = sorted(set(members) - set(listed))
    if missing or extra:
        raise ValueError(f"Archive member list mismatch; missing={missing[:5]} unexpected={extra[:5]}")
    for name, expected in listed.items():
        if not isinstance(expected, str) or _sha256(members[name]) != expected:
            raise ValueError(f"Member hash mismatch: {name}")
    if any(not (name.startswith("experiments/") or name.startswith("predictions/")) for name in members):
        raise ValueError("Archive contains members outside experiments/ and predictions/.")
    return meta, members


def _validate_experiment(payload: dict, name: str) -> dict:
    if not isinstance(payload, dict) or payload.get("schema") != EXPERIMENT_SCHEMA:
        raise ValueError(f"{name}: not an {EXPERIMENT_SCHEMA} record")
    record = payload.get("experiment")
    if not isinstance(record, dict):
        raise ValueError(f"{name}: missing experiment object")
    try:
        experiment_id = int(record.get("id"))
    except (TypeError, ValueError):
        raise ValueError(f"{name}: experiment id is not an integer")
    if experiment_id <= 0:
        raise ValueError(f"{name}: experiment id must be positive")
    for field in ("created_at", "kind"):
        if not isinstance(record.get(field), str) or not record[field]:
            raise ValueError(f"{name}: experiment field {field} is required")
    for field in ("workload", "config", "result", "correctness", "environment"):
        if record.get(field) is not None and not isinstance(record.get(field), dict):
            raise ValueError(f"{name}: experiment field {field} must be an object")
    evidence = record.get("evidence")
    if evidence is not None and (
        not isinstance(evidence, list) or not all(isinstance(item, dict) for item in evidence)
    ):
        raise ValueError(f"{name}: experiment evidence must be a list of objects")
    flags = record.get("quality_flags")
    if flags is not None and not isinstance(flags, list):
        raise ValueError(f"{name}: experiment quality_flags must be a list")
    manifest = payload.get("manifest")
    if manifest is not None and not isinstance(manifest, dict):
        raise ValueError(f"{name}: manifest must be an object")
    return record


def _validate_prediction(payload: dict, name: str) -> tuple[dict, dict | None]:
    if not isinstance(payload, dict) or payload.get("schema") != PREDICTION_SCHEMA:
        raise ValueError(f"{name}: not an {PREDICTION_SCHEMA} record")
    prediction = payload.get("prediction")
    if not isinstance(prediction, dict):
        raise ValueError(f"{name}: missing prediction object")
    for field in ("prediction_id", "target_key", "registered_at", "created_at"):
        if not isinstance(prediction.get(field), str) or not prediction[field]:
            raise ValueError(f"{name}: prediction field {field} is required")
    if not isinstance(prediction.get("registration"), dict):
        raise ValueError(f"{name}: prediction registration must be an object")
    evaluation = payload.get("evaluation")
    if evaluation is not None:
        if not isinstance(evaluation, dict):
            raise ValueError(f"{name}: evaluation must be an object")
        for field in ("evaluation_id", "prediction_id", "evaluated_at"):
            if not isinstance(evaluation.get(field), str) or not evaluation[field]:
                raise ValueError(f"{name}: evaluation field {field} is required")
        if evaluation["prediction_id"] != prediction["prediction_id"]:
            raise ValueError(f"{name}: evaluation does not belong to this prediction")
    return prediction, evaluation


def inspect_archive(path: Path | str) -> dict:
    """Validate an archive without writing anything."""
    meta, members = _load_archive(Path(path))
    experiments = []
    predictions = []
    for name, data in sorted(members.items()):
        try:
            payload = json.loads(data.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError(f"{name}: member is not valid JSON: {exc}") from exc
        if name.startswith("experiments/"):
            experiments.append(_validate_experiment(payload, name))
        else:
            predictions.append(_validate_prediction(payload, name))
    if sorted(record["id"] for record in experiments) != sorted(meta.get("experiment_ids") or []):
        raise ValueError("Archive experiment ids do not match the records it contains.")
    counts = meta.get("counts") or {}
    if counts.get("experiments") != len(experiments):
        raise ValueError("Archive experiment count does not match its contents.")
    duplicates = _duplicate_ids(experiments)
    if duplicates:
        raise ValueError(f"Archive contains duplicate experiment ids: {duplicates}")
    return {
        "archive": str(path),
        "schema": meta["schema"],
        "created_at": meta.get("created_at"),
        "fable_version": meta.get("fable_version"),
        "schema_versions": meta.get("schema_versions"),
        "experiment_ids": [record["id"] for record in experiments],
        "counts": {
            "experiments": len(experiments),
            "predictions": len(predictions),
            "evaluations": sum(1 for _, evaluation in predictions if evaluation),
        },
        "imported_records": meta.get("imported_records") or [],
    }


def _duplicate_ids(experiments: list[dict]) -> list[int]:
    seen: set[int] = set()
    duplicates: list[int] = []
    for record in experiments:
        if record["id"] in seen:
            duplicates.append(record["id"])
        seen.add(record["id"])
    return duplicates


def import_archive(path: Path | str, *, dry_run: bool = False) -> dict:
    """Import a validated archive; duplicates are skipped, never overwritten."""
    path = Path(path)
    summary = inspect_archive(path)
    meta, members = _load_archive(path)

    experiments: list[dict] = []
    prediction_payloads: list[tuple[dict, dict | None]] = []
    for name, data in sorted(members.items()):
        payload = json.loads(data.decode("utf-8"))
        if name.startswith("experiments/"):
            experiments.append(_validate_experiment(payload, name))
        else:
            prediction_payloads.append(_validate_prediction(payload, name))

    existing_experiments = {int(r["id"]) for r in store.list_experiments(limit=1_000_000)}
    to_import = [record for record in experiments if int(record["id"]) not in existing_experiments]
    skipped_experiments = [int(record["id"]) for record in experiments if int(record["id"]) in existing_experiments]
    archived_ids = {int(record["id"]) for record in experiments}

    existing_evals = {
        evaluation.get("prediction_id")
        for evaluation in store.list_evaluations(limit=1_000_000)
        if evaluation
    }
    existing_predictions = {row["prediction_id"] for row in store.list_predictions(limit=1_000_000)}
    predictions_to_import: list[tuple[dict, dict | None]] = []
    skipped_predictions: list[str] = []
    for prediction, evaluation in prediction_payloads:
        if prediction["prediction_id"] in existing_predictions:
            skipped_predictions.append(prediction["prediction_id"])
            continue
        if evaluation is not None:
            experiment_id = evaluation.get("experiment_id")
            if experiment_id is not None and int(experiment_id) not in archived_ids:
                if store.get_experiment(int(experiment_id)) is None:
                    raise ValueError(
                        f"Evaluation {evaluation['evaluation_id']} targets experiment {experiment_id}, "
                        "which is neither in the archive nor in this store."
                    )
            if evaluation["prediction_id"] in existing_evals:
                skipped_predictions.append(prediction["prediction_id"])
                continue
        predictions_to_import.append((prediction, evaluation))

    report = {
        "schema": IMPORT_SCHEMA,
        "archive": str(path),
        "archive_created_at": meta.get("created_at"),
        "fable_version": meta.get("fable_version"),
        "dry_run": bool(dry_run),
        "archive_counts": summary["counts"],
        "experiments": {
            "found": sorted(archived_ids),
            "imported": [] if dry_run else [int(record["id"]) for record in to_import],
            "planned": [int(record["id"]) for record in to_import],
            "skipped_duplicates": sorted(skipped_experiments),
        },
        "predictions": {
            "planned": [prediction["prediction_id"] for prediction, _ in predictions_to_import],
            "imported": [] if dry_run else [prediction["prediction_id"] for prediction, _ in predictions_to_import],
            "skipped_duplicates": sorted(skipped_predictions),
        },
        "evaluations": {
            "planned": [
                evaluation["evaluation_id"]
                for _, evaluation in predictions_to_import
                if evaluation is not None
            ],
            "imported": (
                []
                if dry_run
                else [
                    evaluation["evaluation_id"]
                    for _, evaluation in predictions_to_import
                    if evaluation is not None
                ]
            ),
        },
        "integrity_after": None,
        "warnings": [],
    }
    if dry_run:
        report["warnings"].append("Dry run: nothing was written.")
        return report

    source = str(path.resolve())
    source_installation = (meta.get("source") or {}).get("installation_id")
    for record in to_import:
        store.insert_imported_experiment(
            record,
            source_archive=source,
            source_installation_id=source_installation,
        )
    for prediction, evaluation in predictions_to_import:
        store.insert_imported_prediction(
            {
                "prediction_id": prediction["prediction_id"],
                "target_key": prediction["target_key"],
                "registered_at": prediction["registered_at"],
                "created_at": prediction["created_at"],
                "registration": prediction["registration"],
            },
            source_archive=source,
        )
        if evaluation is not None:
            store.insert_imported_evaluation(evaluation, source_archive=source)

    report["integrity_after"] = store.integrity_report()
    if report["integrity_after"]["integrity"] != "ok":
        report["warnings"].append("SQLite integrity_check did not return 'ok' after import.")
    return report
