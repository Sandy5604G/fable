# FABLE developer guide

This guide is for people changing FABLE itself: the module layout, the store
schema and migration rules, the reproducibility code, and how to run the tests
on a machine without pytest.

**FABLE does not currently establish a general performance advantage over
PyTorch.** Code, tests, documentation and commit messages must not claim one.
The project's governing rule is to report what is true on the machine it runs
on; a change that makes a report more flattering by hiding evidence is a bug.

---

## 1. Layout

```text
fable/
  hardware/        probes, capability discovery, execution planning
  capture/         PyTorch FX capture
  analysis/        AST and graph analysis
  ir/              FABLE IR and fusion candidates
  compiler/        codegen
  kernels/         Triton kernels + PyTorch references
  optimizer/       autotune strategies, fingerprint-keyed cache
  correctness/     tolerance comparison
  benchmark/       timing harness, environment snapshot
  engine.py        plan -> compile -> autotune -> verify -> benchmark, persistence
  store.py         SQLite store, migrations, integrity report
  doctor.py        installation diagnosis (fable.doctor/1)
  repro/
    manifest.py    reproducibility manifest (fable.repro.manifest/1)
    archive.py     export / inspect / import (fable.repro.archive/1 ...)
    reproduce.py   compare, reconstruct, re-execute (fable.repro.reproduction/1)
  research/        history index, explanation, predictions, reports
  api/             FastAPI app and routes
  cli.py           command line interface
  sdk.py           Python SDK
server.py          API + dashboard entry point
frontend/          React dashboard
tests/             unittest modules (+ four pytest-only modules)
docs/              this and the other guides
```

Package metadata lives in `pyproject.toml` (setuptools, name
`fable-kernel-toolkit`, version 3.0.0, console script `fable`).
`fable.__version__` must match the pyproject version; the environment snapshot
and manifests record it.

---

## 2. Code conventions

* Standard library and `from __future__ import annotations` where the module
  already uses it. No new third-party dependencies without a reason recorded in
  the release notes.
* Schemas are strings of the form `fable.<area>/<version>`; bump the trailing
  number when a reader would misinterpret an old payload.
* Every report object gets a `render_text` (ASCII only; the Windows console
  is not UTF-8 by default) and a JSON-serialisable `as_dict`/dict form.
* Absent data is `None`/`null` plus an entry in a `missing` list; never a
  placeholder value, never a value copied from a different run.
* Errors that a caller must branch on are structured: a state name, a reason
  string, and the fallback actually taken.
* Comments explain why, not what. The store's append-only triggers and the
  migration backup exist for reasons worth stating; a loop does not.

---

## 3. Store: schema 4 and migrations

`fable/store.py` is the single writer. Key rules:

* `SCHEMA_VERSION = 4`. `_ensure_schema` creates the base schema, then applies
  each version in `pending` in order, recording it in `schema_migrations`.
* Before applying any pending migration to a non-empty database, the file is
  copied to `backups/fable-pre-migration-v<N>-<timestamp>.db`. Do not remove
  that step; schema changes are the one place where a user's data can be lost.
* Migration 4 (`_add_provenance_columns`) adds `origin`, `source_archive` to
  `experiments`, `predictions`, `prediction_evaluations`, and
  `source_installation_id` to `experiments`. `origin` is `local` when null.
* `_create_prediction_tables` runs unconditionally before the pending
  calculation, because a partially migrated database can record schema 3
  without the tables. It is idempotent; keep it that way.
* `predictions` and `prediction_evaluations` have append-only triggers.
  Imported rows go through `insert_imported_experiment`,
  `insert_imported_prediction` and `insert_imported_evaluation`, which use
  explicit ids and refuse duplicates with a `ValueError`. Do not add an
  "update imported row" path.
* Local-only logic (baseline-suspect flagging) filters on
  `COALESCE(origin, 'local') = 'local'`. Imported records are evidence, not
  new measurements; never let them influence local flags.
* `integrity_report()` is the supported way to inspect the store
  (schema versions, pending migrations, counts including
  `imported_experiments`/`imported_predictions`, trigger presence).

### Adding a migration

1. Append the new version to `SCHEMA_VERSION` and add its block in
   `_ensure_schema` with a `_record_migration(conn, N, description)` call.
2. Make the step idempotent (`_table_exists`, `_column_exists` guards) so a
   crash mid-migration can be retried.
3. Extend `_row_to_dict` and the read queries only with defaults that match the
   column's on-disk meaning (`origin` defaults to `local`).
4. Update the schema assertions in `tests/test_phase8_repro.py`,
   `tests/test_phase2_instrumentation.py` and `tests/test_phase4_prediction.py`.
5. Extend `SUPPORTED_SCHEMA_VERSIONS` in `fable/repro/archive.py`
   automatically via `store.SCHEMA_VERSION`; verify import still rejects a
   fabricated newer version.

---

## 4. Reproducibility modules

* `manifest.build_manifest(experiment_id)` is read-only over the store and the
  explanation layer. It must never execute the model. New fields go under the
  matching section and, when optional, get an entry in `missing` when absent.
  `reproduction_ready` grows only when a new field is genuinely required to
  re-run.
* `archive.export_archive` / `inspect_archive` / `import_archive` share
  `_load_archive`, which validates hashes before any record is parsed. Any new
  member prefix must be added to the loader's prefix check and to
  `archive.json["members"]`.
* `reproduce.reproduce(experiment_id, execute=..., warmup=..., reps=...)`
  returns exactly one outcome from `OUTCOME_LABELS`. Preflight checks run
  before any import of the execution stack, so a CPU-only host reports
  `insufficient_evidence` before `execution_unavailable` when both apply —
  keep that order: the missing dataset is the more useful fact.
* Reconstruction executes the stored model source. Treat it as untrusted input
  in the sense that it must be validated (parameter shapes compared, failure
  reported) rather than adapted.
* The variation threshold (10%) is a module constant. Changing it is a
  reporting change and needs a release note.

---

## 5. Doctor

`fable/doctor.py` emits `fable.doctor/1`: a list of checks with a state, a
summary (`mode`, `execution_ready`, counts, notes), issues, and free disk
space. States are deliberately fine-grained (`available_unverified` vs
`supported`). A check may inspect the machine; it must not execute a kernel or
write to the store beyond what the normal store initialisation does.

When adding a check: give it an id, a human-readable detail, and the honest
state on a machine where the dependency is absent. `render_text` must stay
ASCII.

---

## 6. CLI

`fable/cli.py` holds one `cmd_*` function per subcommand plus argument
registration in `_build_parser`. Conventions:

* `--json` prints the schema-carrying dict; plain output is `render_text`.
* Distinct exit codes carry meaning: 2 for lookup failures, 3 for
  reproduction outcomes other than reproduced/variation, 1 for `doctor
  --strict` on non-executable hosts.
* New commands are registered next to related ones and added to the CLI
  surface test in `tests/test_phase8_repro.py`.

---

## 7. Tests

The development host used for this project has no pytest and no CUDA. The
unittest modules are the supported suite:

```bash
python -m unittest tests.test_phase8_repro -v
python -m unittest discover -s tests
```

`discover` also finds four pytest-only modules
(`test_hardware_scenarios`, `test_hardware_cache`, `test_no_static_hardware`,
`test_hardware_integration`); on a host without pytest these produce import
errors by design. They are part of the suite only where pytest is installed.

Test conventions:

* `tests/test_phase8_repro.py` shows the pattern: swap the data dir, reset
  the store and identity caches in setUp, clear the environment snapshot
  cache, and close every sqlite connection with `contextlib.closing` (Windows
  will otherwise hold the file and the next setUp fails with WinError 32).
* Never point a test at the real data directory. Seed fixtures in a temp dir.
* Assertions about provenance assert both the positive (imported rows carry
  origin and archive path) and the negative (duplicates are skipped, local
  flags ignore imported rows).
* Reproduction tests use fabricated complete/incomplete records; on a CPU
  host the expected outcome for a complete record is `execution_unavailable`.

---

## 8. Packaging and release checks

Before a release:

```bash
python -m fable.cli doctor --json
python -m fable.cli export /tmp/check.zip && python -m fable.cli import /tmp/check.zip --dry-run
python -m unittest discover -s tests
cd frontend && npx tsc --noEmit && npm run build && cd ..
```

Check `pyproject.toml` and `fable/__init__.py` versions agree, and that
`requirements.txt` stays consistent with the extras. `server.py` is declared
as a py-module so `pip install .` ships it; keep it that way or update the
handler in the API tests.
