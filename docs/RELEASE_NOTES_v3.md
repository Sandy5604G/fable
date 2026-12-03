# FABLE 3.0.0 release notes

Release focus: portability and reproducibility. Version 3.0.0 makes FABLE
installable as a package, diagnosable before use, and able to export its
records to another machine and reproduce them there under a named outcome.

**FABLE does not currently establish a general performance advantage over
PyTorch.** No change in this release supports such a claim. What this release
adds is the machinery for another person to install FABLE, inspect a record,
challenge it and re-run it.

---

## New

### Packaging

* `pyproject.toml` (setuptools). Distribution name `fable-kernel-toolkit`,
  version 3.0.0, Python >= 3.10, MIT. Console script `fable`.
* Extras: `gpu` (Triton), `ui` (transformers), `dev` (pytest, httpx), `all`.
* `requirements.txt` rewritten to match, with comments separating history-only
  from GPU and UI installs. The previously empty `setup.py` is gone.

### `fable doctor`

* New command and module (`fable.doctor/1`). Reports the installation mode
  (`history_only` or `cuda_execution`), per-component states, the data
  directory, store integrity and free disk space.
* States distinguish `supported` from `available_unverified`: detecting a GPU
  is not a claim that a kernel runs on it.
* `--strict` exits 1 when execution is unavailable; `--json` for machines.

### Provenance in the store (schema 4)

* Migration 4 adds `origin`, `source_archive` and `source_installation_id`.
  A populated database is backed up to `backups/fable-pre-migration-v4-*.db`
  before the columns are added.
* Existing rows read as `origin: local`; local baseline-suspect flagging now
  ignores imported rows.
* `integrity_report()` gains `imported_experiments` and
  `imported_predictions` counts.

### Reproducibility manifest

* `fable.repro.manifest/1` per experiment: identity, hardware, software,
  workload (including model source SHA-256 and parameter shapes), kernel,
  correctness, benchmark summary, explanation and prediction, data quality.
* A `missing` list names every field that could not be captured, and
  `reproduction_ready` is true only when the fields needed to re-run exist.
  No value is substituted from another run.

### Portable archives

* `fable export <path>` / `fable import <path>` with
  `fable.repro.archive/1`. Zip containing `archive.json` (member hashes,
  schema versions, counts, source installation), one file per experiment and
  one per evaluated prediction.
* Import validates every hash and record before writing, refuses archives from
  a newer schema, skips duplicate ids, rejects orphan evaluations, and tags
  imported rows with their archive and source installation.
* `--dry-run` reports the plan without writing. Export refuses to overwrite
  without `--overwrite` and writes through a temp file.

### Reproduction workflow

* `fable reproduce <id>` with `--compare-only`, `--warmup`, `--reps`,
  `--json`. Field-by-field environment comparison with a comparison class
  (`same_environment`, `same_hardware_different_installation`,
  `cross_environment`, `undetermined`), model reconstruction from the stored
  source with parameter-shape validation, then re-execution and numerical
  comparison.
* Outcomes: `reproduced`, `reproduced_with_variation` (measured ratio differs
  from the original by more than 10%), `correctness_mismatch`,
  `environment_incompatible`, `execution_unavailable`, `insufficient_evidence`,
  `not_attempted`. Exit code 3 for anything other than reproduced/variation.
* Environment snapshot revision 3 adds `fable_version` so a manifest records
  which FABLE produced the result.

### Supporting commands

* `fable explain <id>` — why an experiment won or lost, citing record fields.
* `fable report --format markdown|json` — research report from the store.
* `fable predict list|evaluate|metrics` — inspect and evaluate pre-run
  predictions.

---

## Upgrading

* SQLite stores are upgraded automatically on first access, with a backup file
  written first. Downgrading the schema is not supported; restore the backup.
* Old records remain readable and exportable. Because they predate provenance
  capture, their manifests list the absent fields and `reproduce` reports
  `insufficient_evidence`. This is the honest state of that history and is not
  mitigated by inference.
* Environments without Triton or CUDA can use every read-only, history,
  export/import and reporting feature; execution commands decline with a
  stated reason.

## Documentation

New: [USER_GUIDE.md](USER_GUIDE.md), [RESEARCHER_GUIDE.md](RESEARCHER_GUIDE.md),
[DEVELOPER_GUIDE.md](DEVELOPER_GUIDE.md). Existing documents are unchanged.

## Verification

* 234 unittest tests pass on the development host (Python 3.14, torch 2.9.1
  CPU-only), with 4 pytest-only modules not importable there by design and one
  skip.
* Export → import roundtrip verified against a copy of the development store:
  selected ids imported with `origin: imported` and their archive path,
  duplicate ids skipped, integrity report clean afterwards.
* Reproduction checked in both directions: a complete fabricated record on a
  CPU host returns `execution_unavailable` (correct), a legacy real record
  returns `insufficient_evidence` (correct).
