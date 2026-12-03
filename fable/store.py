"""Experiment and autotune-result persistence (SQLite).

The store is append-oriented. Every optimization run, candidate measurement and
benchmark is reproducible from the stored workload + configuration + environment.

Schema changes are additive and recorded in ``schema_migrations``; applying them
twice is a no-op. A populated database is backed up through SQLite's backup API
before the first migration touches it. Connections are closed after every
operation: sqlite3's context manager commits but does not close.

Per-strategy evidence (samples, kernel identity, launch geometry) lives in
``experiment_evidence`` so the experiment row keeps its original shape.

Predictions and their evaluations live in two append-only tables (migration 3).
Triggers reject UPDATE and DELETE, and each prediction may carry at most one
evaluation, so a recorded prediction cannot be rewritten after the run.
"""

from __future__ import annotations

import json
import math
import sqlite3
import statistics
import threading
from contextlib import closing, contextmanager
from datetime import datetime, timezone
from pathlib import Path

from fable.config import settings

_LOCK = threading.Lock()
_INITIALISED: set[str] = set()

BASELINE_SUSPECT_RULE = "baseline_suspect_v1"
BASELINE_SUSPECT_FACTOR = 3.0
BASELINE_SUSPECT_MIN_GROUP = 4
SCHEMA_VERSION = 4


def db_path() -> Path:
    return settings.data_dir / "fable.db"


def backups_dir() -> Path:
    return settings.data_dir / "backups"


def _connect() -> sqlite3.Connection:
    settings.ensure_dirs()
    conn = sqlite3.connect(db_path(), timeout=15)
    conn.row_factory = sqlite3.Row
    return conn


def _dump(value) -> str:
    return json.dumps(value, default=str, allow_nan=True)


def _load(value):
    if value is None:
        return None
    try:
        return json.loads(value)
    except Exception:
        return value


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


@contextmanager
def _connection():
    settings.ensure_dirs()
    with closing(_connect()) as conn:
        _ensure_schema(conn)
        yield conn


def _ensure_schema(conn: sqlite3.Connection) -> None:
    key = str(db_path())
    if key in _INITIALISED:
        return
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS experiments (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            created_at TEXT NOT NULL,
            kind TEXT NOT NULL,
            kernel TEXT,
            strategy TEXT,
            workload_json TEXT,
            config_json TEXT,
            result_json TEXT,
            correctness_json TEXT,
            environment_json TEXT,
            notes TEXT
        )
        """
    )
    conn.execute("CREATE INDEX IF NOT EXISTS idx_experiments_kind ON experiments(kind)")
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS experiment_evidence (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            experiment_id INTEGER NOT NULL,
            strategy TEXT,
            payload_json TEXT NOT NULL,
            created_at TEXT NOT NULL
        )
        """
    )
    conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_evidence_experiment ON experiment_evidence(experiment_id)"
    )
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS schema_migrations (
            version INTEGER PRIMARY KEY,
            applied_at TEXT NOT NULL,
            detail TEXT
        )
        """
    )
    # Idempotent: a partially migrated database may record schema 3 without
    # having the tables, and every later read expects them to exist.
    _create_prediction_tables(conn)
    applied = {row[0] for row in conn.execute("SELECT version FROM schema_migrations")}
    pending = [version for version in range(1, SCHEMA_VERSION + 1) if version not in applied]
    conn.commit()
    if pending and _count(conn, "experiments") > 0:
        _backup_before_migration(conn, pending[0])
    if 1 in pending:
        if not _column_exists(conn, "experiments", "quality_flags"):
            conn.execute("ALTER TABLE experiments ADD COLUMN quality_flags TEXT")
        _record_migration(conn, 1, "add experiments.quality_flags")
    if 2 in pending:
        flagged = _flag_suspect_baselines(conn)
        _record_migration(conn, 2, f"{BASELINE_SUSPECT_RULE}: flagged {flagged} record(s)")
    if 3 in pending:
        _create_prediction_tables(conn)
        _record_migration(conn, 3, "add append-only predictions and prediction_evaluations")
    if 4 in pending:
        _add_provenance_columns(conn)
        _record_migration(conn, 4, "add origin and archive provenance to stored records")
    conn.commit()
    _INITIALISED.add(key)


def _add_provenance_columns(conn: sqlite3.Connection) -> None:
    for table in ("experiments", "predictions", "prediction_evaluations"):
        if not _table_exists(conn, table):
            continue
        if not _column_exists(conn, table, "origin"):
            conn.execute(f"ALTER TABLE {table} ADD COLUMN origin TEXT")
        if not _column_exists(conn, table, "source_archive"):
            conn.execute(f"ALTER TABLE {table} ADD COLUMN source_archive TEXT")
    if _table_exists(conn, "experiments") and not _column_exists(
        conn, "experiments", "source_installation_id"
    ):
        conn.execute("ALTER TABLE experiments ADD COLUMN source_installation_id TEXT")


def _table_exists(conn: sqlite3.Connection, table: str) -> bool:
    return (
        conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (table,)
        ).fetchone()
        is not None
    )


def _create_prediction_tables(conn: sqlite3.Connection) -> None:
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS predictions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            prediction_id TEXT NOT NULL UNIQUE,
            target_key TEXT NOT NULL,
            payload_json TEXT NOT NULL,
            registered_at TEXT NOT NULL,
            created_at TEXT NOT NULL
        )
        """
    )
    conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_predictions_target ON predictions(target_key)"
    )
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS prediction_evaluations (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            evaluation_id TEXT NOT NULL UNIQUE,
            prediction_id TEXT NOT NULL UNIQUE,
            experiment_id INTEGER,
            payload_json TEXT NOT NULL,
            evaluated_at TEXT NOT NULL
        )
        """
    )
    conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_evaluations_experiment "
        "ON prediction_evaluations(experiment_id)"
    )
    for table in ("predictions", "prediction_evaluations"):
        for operation in ("UPDATE", "DELETE"):
            conn.execute(
                f"CREATE TRIGGER IF NOT EXISTS {table}_append_only_{operation.lower()} "
                f"BEFORE {operation} ON {table} BEGIN "
                f"SELECT RAISE(ABORT, '{table} rows are append-only'); END"
            )


def _count(conn: sqlite3.Connection, table: str) -> int:
    try:
        return int(conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0])
    except sqlite3.Error:
        return 0


def _column_exists(conn: sqlite3.Connection, table: str, column: str) -> bool:
    return any(row[1] == column for row in conn.execute(f"PRAGMA table_info({table})"))


def _record_migration(conn: sqlite3.Connection, version: int, detail: str) -> None:
    conn.execute(
        "INSERT OR IGNORE INTO schema_migrations (version, applied_at, detail) VALUES (?, ?, ?)",
        (version, _now(), detail),
    )


def _unique_backup_path(prefix: str) -> Path:
    """Backup names include microseconds and never reuse an existing file."""
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    dest = backups_dir() / f"{prefix}-{stamp}.db"
    counter = 1
    while dest.exists():
        dest = backups_dir() / f"{prefix}-{stamp}-{counter}.db"
        counter += 1
    return dest


def _backup_before_migration(conn: sqlite3.Connection, version: int) -> Path:
    dest = _unique_backup_path(f"fable-pre-migration-v{version}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(dest)) as target:
        conn.backup(target)
    return dest


def _baseline_group_key(kernel: str | None, workload: dict) -> str:
    dims = workload.get("dims") or {}
    return json.dumps(
        {
            "kernel": kernel,
            "dims": {name: dims.get(name) for name in ("M", "K", "H", "N")},
            "dtype": workload.get("dtype"),
            "gated": workload.get("gated"),
            "activation": workload.get("activation"),
        },
        sort_keys=True,
    )


def _flag_suspect_baselines(conn: sqlite3.Connection) -> int:
    """Annotate baselines that sit far above their peer group.

    A record is flagged only when its group has at least
    ``BASELINE_SUSPECT_MIN_GROUP`` measured baselines and the baseline exceeds
    ``BASELINE_SUSPECT_FACTOR`` times the group median. The measurements are
    never changed; only ``quality_flags`` is appended to.
    """
    query = "SELECT id, kernel, workload_json, result_json, quality_flags FROM experiments WHERE kind = 'optimize'"
    if _column_exists(conn, "experiments", "origin"):
        query += " AND COALESCE(origin, 'local') = 'local'"
    rows = conn.execute(query).fetchall()
    groups: dict[str, list] = {}
    for row in rows:
        result = _load(row["result_json"]) or {}
        baseline = result.get("baseline_median_ms")
        if not isinstance(baseline, (int, float)) or not math.isfinite(baseline) or baseline <= 0:
            continue
        workload = _load(row["workload_json"]) or {}
        groups.setdefault(_baseline_group_key(row["kernel"], workload), []).append((row, float(baseline)))

    flagged = 0
    for key, members in groups.items():
        if len(members) < BASELINE_SUSPECT_MIN_GROUP:
            continue
        median = statistics.median([baseline for _, baseline in members])
        if median <= 0:
            continue
        for row, baseline in members:
            ratio = baseline / median
            if ratio <= BASELINE_SUSPECT_FACTOR:
                continue
            flags = _load(row["quality_flags"]) or []
            if not isinstance(flags, list):
                flags = []
            if any(isinstance(flag, dict) and flag.get("code") == "baseline_suspect" for flag in flags):
                continue
            flags.append(
                {
                    "code": "baseline_suspect",
                    "rule": BASELINE_SUSPECT_RULE,
                    "group": json.loads(key),
                    "group_median_baseline_ms": median,
                    "baseline_median_ms": baseline,
                    "ratio_vs_group_median": ratio,
                    "reason": (
                        f"Baseline is {ratio:.1f}x the median of {len(members)} records with the same "
                        "kernel, shape, dtype and activation; the measurement is kept as recorded."
                    ),
                }
            )
            conn.execute(
                "UPDATE experiments SET quality_flags = ? WHERE id = ?", (_dump(flags), row["id"])
            )
            flagged += 1
    return flagged


def save_experiment(
    kind: str,
    *,
    kernel: str | None = None,
    strategy: str | None = None,
    workload: dict | None = None,
    config: dict | None = None,
    result: dict | None = None,
    correctness: dict | None = None,
    environment: dict | None = None,
    notes: str | None = None,
    evidence: list[dict] | None = None,
) -> int:
    created = _now()
    with _LOCK, _connection() as conn:
        cursor = conn.execute(
            """
            INSERT INTO experiments
            (created_at, kind, kernel, strategy, workload_json, config_json, result_json,
             correctness_json, environment_json, notes)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                created,
                kind,
                kernel,
                strategy,
                _dump(workload or {}),
                _dump(config or {}),
                _dump(result or {}),
                _dump(correctness or {}),
                _dump(environment or {}),
                notes,
            ),
        )
        experiment_id = int(cursor.lastrowid)
        for item in evidence or []:
            conn.execute(
                "INSERT INTO experiment_evidence (experiment_id, strategy, payload_json, created_at) "
                "VALUES (?, ?, ?, ?)",
                (experiment_id, item.get("strategy"), _dump(item), created),
            )
        if kind == "optimize":
            _flag_suspect_baselines(conn)
        conn.commit()
        return experiment_id


def list_experiments(limit: int = 50, kind: str | None = None) -> list[dict]:
    query = "SELECT * FROM experiments"
    params: list = []
    if kind:
        query += " WHERE kind = ?"
        params.append(kind)
    query += " ORDER BY id DESC LIMIT ?"
    params.append(int(limit))
    with _LOCK, _connection() as conn:
        rows = conn.execute(query, params).fetchall()
    return [_row_to_dict(row) for row in rows]


def get_experiment(experiment_id: int) -> dict | None:
    with _LOCK, _connection() as conn:
        row = conn.execute("SELECT * FROM experiments WHERE id = ?", (experiment_id,)).fetchone()
        if row is None:
            return None
        evidence = [
            _load(item["payload_json"])
            for item in conn.execute(
                "SELECT payload_json FROM experiment_evidence WHERE experiment_id = ? ORDER BY id",
                (experiment_id,),
            )
        ]
    record = _row_to_dict(row)
    record["evidence"] = evidence
    return record


def compare_experiments(ids: list[int]) -> list[dict]:
    results = []
    for experiment_id in ids:
        row = get_experiment(experiment_id)
        if row:
            results.append(row)
    return results


def _row_to_dict(row: sqlite3.Row) -> dict:
    keys = row.keys()
    flags = _load(row["quality_flags"]) if "quality_flags" in keys else None
    return {
        "id": row["id"],
        "created_at": row["created_at"],
        "kind": row["kind"],
        "kernel": row["kernel"],
        "strategy": row["strategy"],
        "workload": _load(row["workload_json"]),
        "config": _load(row["config_json"]),
        "result": _load(row["result_json"]),
        "correctness": _load(row["correctness_json"]),
        "environment": _load(row["environment_json"]),
        "quality_flags": flags if isinstance(flags, list) else [],
        "origin": (row["origin"] if "origin" in keys and row["origin"] else "local"),
        "source_archive": row["source_archive"] if "source_archive" in keys else None,
        "source_installation_id": (
            row["source_installation_id"] if "source_installation_id" in keys else None
        ),
        "notes": row["notes"],
    }


def count_experiments() -> int:
    with _LOCK, _connection() as conn:
        return _count(conn, "experiments")


def save_prediction(registration: dict, *, target_key: str) -> int:
    """Store one registration. The row can never be updated or deleted."""
    prediction = registration["prediction"]
    created = _now()
    try:
        with _LOCK, _connection() as conn:
            cursor = conn.execute(
                "INSERT INTO predictions "
                "(prediction_id, target_key, payload_json, registered_at, created_at) "
                "VALUES (?, ?, ?, ?, ?)",
                (
                    prediction["prediction_id"],
                    target_key,
                    _dump(registration),
                    prediction["registered_at"],
                    created,
                ),
            )
            conn.commit()
            return int(cursor.lastrowid)
    except sqlite3.IntegrityError as exc:
        raise ValueError(f"prediction {prediction['prediction_id']} is already stored") from exc


def get_prediction(prediction_id: str) -> dict | None:
    with _LOCK, _connection() as conn:
        row = conn.execute(
            "SELECT id, prediction_id, target_key, payload_json, registered_at, created_at, "
            "origin, source_archive FROM predictions WHERE prediction_id = ?",
            (prediction_id,),
        ).fetchone()
    if row is None:
        return None
    return {
        "id": row["id"],
        "prediction_id": row["prediction_id"],
        "target_key": row["target_key"],
        "registered_at": row["registered_at"],
        "created_at": row["created_at"],
        "origin": row["origin"] or "local",
        "source_archive": row["source_archive"],
        "registration": _load(row["payload_json"]),
    }


def list_predictions(limit: int = 500) -> list[dict]:
    with _LOCK, _connection() as conn:
        rows = conn.execute(
            "SELECT id, prediction_id, target_key, payload_json, registered_at, created_at, "
            "origin, source_archive FROM predictions ORDER BY id LIMIT ?",
            (int(limit),),
        ).fetchall()
    return [
        {
            "id": row["id"],
            "prediction_id": row["prediction_id"],
            "target_key": row["target_key"],
            "registered_at": row["registered_at"],
            "created_at": row["created_at"],
            "origin": row["origin"] or "local",
            "source_archive": row["source_archive"],
            "registration": _load(row["payload_json"]),
        }
        for row in rows
    ]


def find_unevaluated_prediction(target_key: str, method: str) -> dict | None:
    with _LOCK, _connection() as conn:
        rows = conn.execute(
            "SELECT p.prediction_id, p.payload_json FROM predictions p "
            "LEFT JOIN prediction_evaluations e ON e.prediction_id = p.prediction_id "
            "WHERE p.target_key = ? AND e.id IS NULL ORDER BY p.id",
            (target_key,),
        ).fetchall()
    for row in rows:
        registration = _load(row["payload_json"]) or {}
        if (registration.get("context") or {}).get("method") == method:
            return {"prediction_id": row["prediction_id"], "registration": registration}
    return None


def save_evaluation(evaluation: dict) -> int:
    """Store the single evaluation a prediction may have."""
    try:
        with _LOCK, _connection() as conn:
            cursor = conn.execute(
                "INSERT INTO prediction_evaluations "
                "(evaluation_id, prediction_id, experiment_id, payload_json, evaluated_at) "
                "VALUES (?, ?, ?, ?, ?)",
                (
                    evaluation["evaluation_id"],
                    evaluation["prediction_id"],
                    evaluation.get("experiment_id"),
                    _dump(evaluation),
                    evaluation["evaluated_at"],
                ),
            )
            conn.commit()
            return int(cursor.lastrowid)
    except sqlite3.IntegrityError as exc:
        raise ValueError(
            f"prediction {evaluation.get('prediction_id')} already has an evaluation; "
            "evaluations are single-use and append-only"
        ) from exc


def get_evaluation(prediction_id: str) -> dict | None:
    with _LOCK, _connection() as conn:
        row = conn.execute(
            "SELECT payload_json FROM prediction_evaluations WHERE prediction_id = ?",
            (prediction_id,),
        ).fetchone()
    return _load(row["payload_json"]) if row else None


def list_evaluations(limit: int = 500) -> list[dict]:
    with _LOCK, _connection() as conn:
        rows = conn.execute(
            "SELECT payload_json FROM prediction_evaluations ORDER BY id LIMIT ?",
            (int(limit),),
        ).fetchall()
    return [_load(row["payload_json"]) for row in rows]


def count_predictions() -> int:
    with _LOCK, _connection() as conn:
        return _count(conn, "predictions")


def backup_database(dest: Path | str | None = None) -> Path:
    """Consistent copy of the database through SQLite's backup API."""
    if dest is None:
        dest = _unique_backup_path("fable")
    dest = Path(dest)
    if dest.exists():
        raise FileExistsError(f"Refusing to overwrite an existing backup: {dest}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    with _LOCK, closing(sqlite3.connect(db_path(), timeout=15)) as source, closing(
        sqlite3.connect(dest)
    ) as target:
        source.backup(target)
    return dest


def _validate_database(path: Path) -> dict:
    if not path.exists():
        raise ValueError(f"Backup source does not exist: {path}")
    with closing(sqlite3.connect(path)) as conn:
        integrity = conn.execute("PRAGMA integrity_check").fetchone()[0]
        tables = {row[0] for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        experiments = 0
        if "experiments" in tables:
            experiments = int(conn.execute("SELECT COUNT(*) FROM experiments").fetchone()[0])
    if integrity != "ok":
        raise ValueError(f"Backup failed SQLite integrity_check: {integrity}")
    if "experiments" not in tables:
        raise ValueError("Backup does not contain an experiments table.")
    return {"integrity": integrity, "experiments": experiments, "tables": sorted(tables)}


def restore_database(source: Path | str, *, confirm: bool = False) -> dict:
    """Replace the live database with a validated backup.

    Refuses to run without ``confirm=True`` and always keeps a backup of the
    database it replaces.
    """
    if not confirm:
        raise ValueError(
            "restore_database replaces the live database; pass confirm=True after validating the backup."
        )
    source = Path(source)
    report = _validate_database(source)
    previous = None
    if db_path().exists() and _count_file(db_path()) > 0:
        previous = backup_database()
    with _LOCK, closing(sqlite3.connect(source)) as src, closing(sqlite3.connect(db_path())) as target:
        src.backup(target)
    _INITIALISED.discard(str(db_path()))
    return {
        "restored_from": str(source),
        "previous_database_backup": str(previous) if previous else None,
        "experiments": report["experiments"],
    }


def _count_file(path: Path) -> int:
    if not path.exists():
        return 0
    with closing(sqlite3.connect(path)) as conn:
        try:
            return int(conn.execute("SELECT COUNT(*) FROM experiments").fetchone()[0])
        except sqlite3.Error:
            return 0


def integrity_report() -> dict:
    with _LOCK, _connection() as conn:
        integrity = conn.execute("PRAGMA integrity_check").fetchone()[0]
        experiments = _count(conn, "experiments")
        evidence = _count(conn, "experiment_evidence")
        orphan_evidence = int(
            conn.execute(
                "SELECT COUNT(*) FROM experiment_evidence "
                "WHERE experiment_id NOT IN (SELECT id FROM experiments)"
            ).fetchone()[0]
        )
        flagged = int(
            conn.execute(
                "SELECT COUNT(*) FROM experiments WHERE quality_flags LIKE '%baseline_suspect%'"
            ).fetchone()[0]
        )
        versions = [row[0] for row in conn.execute("SELECT version FROM schema_migrations ORDER BY version")]
        predictions = _count(conn, "predictions")
        evaluations = _count(conn, "prediction_evaluations")
        imported_experiments = int(
            conn.execute(
                "SELECT COUNT(*) FROM experiments WHERE COALESCE(origin, 'local') = 'imported'"
            ).fetchone()[0]
        )
        imported_predictions = int(
            conn.execute(
                "SELECT COUNT(*) FROM predictions WHERE COALESCE(origin, 'local') = 'imported'"
            ).fetchone()[0]
        )
    return {
        "path": str(db_path()),
        "integrity": integrity,
        "experiments": experiments,
        "evidence_rows": evidence,
        "orphan_evidence": orphan_evidence,
        "predictions": predictions,
        "prediction_evaluations": evaluations,
        "imported_experiments": imported_experiments,
        "imported_predictions": imported_predictions,
        "baseline_suspect_records": flagged,
        "schema_versions": versions,
        "pending_migrations": [v for v in range(1, SCHEMA_VERSION + 1) if v not in versions],
    }


def insert_imported_experiment(
    record: dict,
    *,
    source_archive: str,
    source_installation_id: str | None = None,
) -> int:
    """Insert a record exported by another installation, keeping its identity.

    The row is tagged ``origin='imported'``; it never becomes a local
    measurement. Duplicate ids are refused rather than overwritten.
    """
    experiment_id = int(record["id"])
    created = record["created_at"]
    with _LOCK, _connection() as conn:
        if conn.execute("SELECT 1 FROM experiments WHERE id = ?", (experiment_id,)).fetchone():
            raise ValueError(f"experiment {experiment_id} already exists in this store")
        conn.execute(
            """
            INSERT INTO experiments
            (id, created_at, kind, kernel, strategy, workload_json, config_json, result_json,
             correctness_json, environment_json, notes, quality_flags, origin, source_archive,
             source_installation_id)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'imported', ?, ?)
            """,
            (
                experiment_id,
                created,
                record.get("kind"),
                record.get("kernel"),
                record.get("strategy"),
                _dump(record.get("workload") or {}),
                _dump(record.get("config") or {}),
                _dump(record.get("result") or {}),
                _dump(record.get("correctness") or {}),
                _dump(record.get("environment") or {}),
                record.get("notes"),
                _dump(record.get("quality_flags") or []),
                source_archive,
                source_installation_id,
            ),
        )
        for item in record.get("evidence") or []:
            conn.execute(
                "INSERT INTO experiment_evidence (experiment_id, strategy, payload_json, created_at) "
                "VALUES (?, ?, ?, ?)",
                (experiment_id, item.get("strategy"), _dump(item), created),
            )
        conn.commit()
        return experiment_id


def insert_imported_prediction(row: dict, *, source_archive: str) -> int:
    """Import an append-only prediction registration under its original id."""
    try:
        with _LOCK, _connection() as conn:
            cursor = conn.execute(
                "INSERT INTO predictions "
                "(prediction_id, target_key, payload_json, registered_at, created_at, origin, source_archive) "
                "VALUES (?, ?, ?, ?, ?, 'imported', ?)",
                (
                    row["prediction_id"],
                    row["target_key"],
                    _dump(row["registration"]),
                    row["registered_at"],
                    row["created_at"],
                    source_archive,
                ),
            )
            conn.commit()
            return int(cursor.lastrowid)
    except sqlite3.IntegrityError as exc:
        raise ValueError(f"prediction {row.get('prediction_id')} already exists in this store") from exc


def insert_imported_evaluation(evaluation: dict, *, source_archive: str) -> int:
    """Import an append-only prediction evaluation under its original id."""
    try:
        with _LOCK, _connection() as conn:
            cursor = conn.execute(
                "INSERT INTO prediction_evaluations "
                "(evaluation_id, prediction_id, experiment_id, payload_json, evaluated_at, "
                "origin, source_archive) VALUES (?, ?, ?, ?, ?, 'imported', ?)",
                (
                    evaluation["evaluation_id"],
                    evaluation["prediction_id"],
                    evaluation.get("experiment_id"),
                    _dump(evaluation),
                    evaluation["evaluated_at"],
                    source_archive,
                ),
            )
            conn.commit()
            return int(cursor.lastrowid)
    except sqlite3.IntegrityError as exc:
        raise ValueError(
            f"evaluation {evaluation.get('evaluation_id') or evaluation.get('prediction_id')} "
            "already exists in this store"
        ) from exc


def reset_state_for_tests() -> None:
    """Forget which paths have been migrated (tests that swap data_dir)."""
    _INITIALISED.clear()
