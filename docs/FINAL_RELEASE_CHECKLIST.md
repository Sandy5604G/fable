# Final release checklist — FABLE 3.0.0

Work Package 9 of the Final Integration & Capstone Validation milestone.
Severity levels: P0 blocks a trustworthy release; P1 significant limitation;
P2 improvement.

## 1. Acceptance criteria

| # | Criterion | Status | Evidence |
| --- | --- | --- | --- |
| A1 | Clean installation succeeds | PASS | wheel installed into a fresh venv; console script runs; `server.py` ships |
| A2 | Historical data remains intact | PASS | 14 experiments before and after every validation step; store opened read-only for tests |
| A3 | Core tests pass where test dependencies exist | PASS with stated limit | 231 unittest tests, 1 skip, 0 failures; 5 pytest-only modules cannot import without pytest on this host |
| A4 | GPU limitations are explicit | PASS | doctor `history_only`; dashboard CPU badge; reports mark GPU stages NOT EXECUTED |
| A5 | Benchmark results are traceable | PASS for stored records | each record carries environment, dims, medians, correctness, flags; legacy records lack fingerprint |
| A6 | Explanations are evidence-backed | PASS | 0 verified causes on real data; inferred/suspected/unknown and counter-tests not run are labelled; invalid explanations refused (CLI defect fixed) |
| A7 | Prediction evaluation respects temporal integrity | PASS in tests; not exercised on real data | 36 tests; 0 stored predictions; accuracy reported unavailable |
| A8 | Impact reports preserve assumptions and labels | PASS | live simulate reported 0.9804x as `regression: true`; report carries category, model versions, sources, limitations |
| A9 | Export/import preserves provenance | PASS | 14-record roundtrip, origin imported, flags preserved, tamper and schema rejection verified |
| A10 | Database restore tested | PASS | backup via the SQLite backup API; restore into a fresh store is byte-identical to the backup; content digest match; append-only triggers enforced; the real store was only read (evidence/final-restore-check.txt) |
| A11 | Dashboard navigation and deep links work | PASS | 9 pages walked live; experiment 12 id stable across Atlas → Why → Impact → History |
| A12 | Documentation matches release | PASS | USER / RESEARCHER / DEVELOPER guides, RELEASE_NOTES_v3, this milestone's reports |
| A13 | No unsupported performance claims | PASS | see the standing statement below |

**Standing statement:** FABLE does not currently establish a general
performance advantage over PyTorch.

## 2. Open items by severity

| Severity | Item | Disposition |
| --- | --- | --- |
| P0 | none | — |
| P1 | GPU execution, repeat benchmarks and cross-machine reproduction not performed on the validation host | Explicitly reported as NOT PERFORMED; requires a supported NVIDIA CUDA + Triton host. `fable doctor --strict` gates this in CI |
| P1 | Legacy records cannot be reproduced (no model source, parameter shapes, kernel hashes, fingerprint) | Reported as `insufficient_evidence`; not retrofitted |
| P1 | Five pytest-only test modules do not run without pytest on this host | Documented; they run where pytest is installed. Not counted as passing |
| P1 | No real prediction has been evaluated, so predictive accuracy is unavailable | By design; accuracy withholds a figure below the minimum sample |
| P2 | Interrupted-write recovery not rehearsed | SQLite journal handles it; a rehearsal is future work |
| P2 | Loading/error states in the dashboard not captured | Local response times were too short; error injection is future work |
| P2 | Settings/About pages not screenshotted this milestone | Purely informational pages |

## 3. Release artifacts

| Artifact | Path | Checksum |
| --- | --- | --- |
| Final validation package | `dist/fable-3.0.0-final-2026-11-24.zip` | recorded in the `.sha256` file next to it |
| Release candidate wheel | `dist/fable_kernel_toolkit-3.0.0-py3-none-any.whl` | `8517256f648d9955…` |
| Phase 8 milestone package (frozen, unchanged) | `dist/fable-3.0.0-phase8-2026-11-24.zip` | `03360abb462a7743…` |

## 4. Sign-off

The release candidate is signed off as **ready for capstone submission with
declared limitations**. The validations above were performed on the host
described in the validation matrix; validations requiring GPU hardware are
listed as not performed, never as passed.
