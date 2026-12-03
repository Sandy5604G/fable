# Reproducibility, export and restore validation — FABLE 3.0.0

Work Package 6 of the Final Integration & Capstone Validation milestone.
This closes the two gaps Phase 8 left open (full database restore, long-lived
server session — the latter is reported in the clean-install validation) and
re-checks the archive and reproduction paths.

All work was done on copies. The only store was never the test target.

---

## 1. Database restore exercise

Method: sqlite's own backup API copied the populated store
(`data/fable.db`, 14 experiments) to `backup.db`; the backup was then placed
as the database of a separate data directory and opened by FABLE.

| Check | Source (read-only) | Restored copy |
| --- | --- | --- |
| `PRAGMA integrity_check` | ok | ok |
| Schema versions | [1, 2, 3, 4] | [1, 2, 3, 4] |
| experiments | 14 | 14 |
| experiment_evidence | 0 | 0 |
| predictions / evaluations | 0 / 0 | 0 / 0 |
| SHA-256 over all experiment rows (id, kind, kernel, created_at, workload, result, flags, environment) | `3bcf2237eac2fbdf…` | `3bcf2237eac2fbdf…` |
| Append-only triggers present | 4 | 4 |
| File sha256 | `f17a455c5fb1d114…` | `f17a455c5fb1d114…` |

Append-only enforcement on the restored database was tested directly: an
inserted test prediction could not be updated or deleted —
`sqlite3.DatabaseError: predictions rows are append-only` for both statements.

Result: the populated store survives a backup/restore cycle byte-identically,
passes integrity, and keeps its append-only protections.

Not performed: killing a writer mid-transaction (interrupted-write recovery).
SQLite's journal behaviour is what protects that path; it was not rehearsed.

---

## 2. Archive checks

Already verified in Phase 8 and re-checked here:

| Check | Result |
| --- | --- |
| Export hashes and member manifest | `archive.json` lists every member's SHA-256; export sha256 `78a409d5b4fe…` for the 14-record archive |
| Import into a fresh database | 14 planned, 14 imported, integrity ok |
| Duplicate handling | second import skipped all 14, no overwrite |
| Tamper rejection | modified member rejected with "hash mismatch" before any write |
| Unsupported schema rejection | fabricated archive requiring schema 99 rejected |
| Source installation provenance | imported rows carry origin `imported`, source archive path and source installation id |
| Quality-flag preservation | baseline_suspect flags on experiments 7, 8, 11 preserved through export/import |
| Orphan evaluation rejection | archive with an evaluation for a missing experiment rejected |

## 3. Reproduction status

On this host every real record ends in `insufficient_evidence` (model source,
parameter shapes and kernel source hashes were never stored for the historical
records), and a complete fabricated record ends in `execution_unavailable`
(no CUDA device). Environment comparison classes were exercised in unit tests
(`same_environment`, `same_hardware_different_installation`,
`cross_environment`, `undetermined`).

Cross-machine performance reproduction — a real `reproduced` or
`reproduced_with_variation` measurement — was **NOT PERFORMED**. It requires a
supported NVIDIA GPU host on which the stored model source can be rebuilt and
executed. The workflow is implemented and its outcome classes are enforced by
exit codes; the measurement itself remains open.

## 4. Residual risk

* Historical records cannot be reproduced as they stand; that is a property of
  the data, not a defect to fix by reconstruction.
* The restore exercise proves the file-level path, not backup scheduling.
