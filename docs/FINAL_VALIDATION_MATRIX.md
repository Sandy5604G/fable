# Final validation matrix — FABLE 3.0.0

Work Package 1 of the Final Integration & Capstone Validation milestone:
scope freeze and requirements traceability.

**Scope freeze.** Feature development stops at the 3.0.0 release candidate.
The reference artifacts for this milestone are:

* wheel `dist/fable_kernel_toolkit-3.0.0-py3-none-any.whl`
* Phase 8 milestone package `dist/fable-3.0.0-phase8-2026-11-24.zip`,
  sha256 `03360abb462a77433287b639d6e9267aeede6a9d2baaebade87a559f6df1e8e9`
  — frozen and not modified by this milestone. The final delivery will be a
  separate package with its own checksum.

Any change discovered during validation is either a defect fix (which gets its
own post-checkpoint package) or is recorded here as a known limitation. No
capability is added to make a test pass.

**Standing statement.** FABLE does not currently establish a general
performance advantage over PyTorch. FABLE is a system for investigating,
measuring and explaining kernel optimisation on the hardware where experiments
are executed.

---

## 1. Status vocabulary

A capability is described by separate facts, never one combined mark:

| Dimension | Values used below |
| --- | --- |
| Implemented | yes / partial / no |
| Automated tests | module and count actually run on this host |
| Real stored data | what the 14-record store proves, or does not |
| GPU hardware | validated on a CUDA device in this milestone, or not |
| Known limitation | the specific open gap |

"Tests pass" is not "validated on hardware". "Metadata matches" is not
"reproduced".

---

## 2. Validation host

| Fact | Value (reported by `fable doctor`) |
| --- | --- |
| OS | Windows 11 (AMD64) |
| Python | 3.14.0 |
| PyTorch | 2.9.1+cpu (CPU build) |
| CUDA device | none detected |
| Triton | not installed |
| Driver present | NVIDIA driver 610.91 reported, no CUDA device visible to PyTorch |
| Mode | history_only |
| Store | `data/fable.db`, schema [1, 2, 3, 4], integrity ok |
| Records | 14 experiments, 0 evidence rows, 0 predictions, 0 evaluations, 0 imported |

This host can validate analysis, persistence, explanation, research, impact,
export/import, diagnostics and the dashboard. It cannot execute Triton kernels,
benchmark on a GPU, or perform a real cross-machine reproduction. Items that
need that capability are marked **not validated**, not failed and not passed.

---

## 3. Requirements traceability

| ID | Phase | Capability | Implemented | Automated tests | Real stored data | GPU hardware | Known limitation |
| --- | --- | --- | --- | --- | --- | --- | --- |
| R1 | 1 | Evidence contract (schemas, validation) | yes | `test_explanation_contract` 27 pass | schema is enforced for new rows; the 14 historical experiments contain 0 evidence rows | not applicable (schema level) | History predating the contract cannot be retrofitted without inventing evidence |
| R2 | 2 | Instrumentation, persistence, identity, migrations | yes | `test_phase2_instrumentation` 24 pass, 1 skip (real-GPU test) | 14 experiments persisted; snapshots for those rows predate the fingerprint/installation-id fields; schema migrates to 4 with backup | not validated here (no CUDA device) | Historical environment records are revision 2: no hardware fingerprint, no installation id |
| R3 | 3 | Automated explanations (why it won or lost) | yes | `test_phase3_explanation` 25 pass | `explain 12` returns parity (0.99x), 0 verified causes, 2 inferred, 1 suspected, 12 unknown, 0 counter-tests executed, 0 kernel source hashes | not applicable (derived from stored evidence) | Verified causes require evidence rows that historical records do not have; counter-tests are reported as not run |
| R4 | 4 | Prediction registration and evaluation | yes | `test_phase4_prediction` 36 pass | 0 predictions and 0 evaluations stored; calibration is reported unavailable (insufficient sample) | not applicable | Predictive accuracy has never been computed against real evaluated experiments |
| R5 | 5 | Research intelligence (Atlas, Failure Library, insights) | yes | `test_phase5_research` 46 pass | Atlas and failure views were exercised read-only over the 14 records in Phase 7; store counts unchanged after browsing | not applicable | UI re-walkthrough is scheduled in WP7 of this milestone |
| R6 | 6 | Impact Explorer (simulation, Amdahl, capacity, deployment, trade-offs, report) | yes | `test_phase6_impact` 40 pass | candidates are refused where inputs are missing; manifests report `impact.available: false` | not applicable | No measured end-to-end model context exists, so impact stays projected and labelled |
| R7 | 7 | Unified dashboard and research API | yes | `test_phase7_api` 13 pass; `test_frontend_dynamic` is pytest-only and does not import on this host | pages read the real store; overview shows integrity, counts and exclusions (#7, #8, #11 baseline-suspect; #5 no baseline) | not applicable | Live browser re-walkthrough with screenshots is WP7 of this milestone |
| R8 | 8 | Packaging, doctor, manifest, archive, reproduction, docs | yes | `test_phase8_repro` 20 pass | wheel installs into a clean venv; 14 records export and import with provenance; reproduce returns insufficient_evidence on legacy records | reproduction not validated (no CUDA device); execution_unavailable is the honest outcome here | Cross-machine performance reproduction untested; full database restore exercise outstanding until WP6 |

Additional suite facts (reported from this host):

* 231 unittest tests across the nine importable modules, 1 skip, 0 failures.
* 4 modules are pytest-only (`test_hardware_scenarios`, `test_hardware_cache`,
  `test_no_static_hardware`, `test_hardware_integration`) plus
  `test_frontend_dynamic`; without pytest they produce import errors. They are
  counted as an environment limitation, not as passing tests.
* `npx tsc --noEmit` clean; Vite production build succeeds.

---

## 4. Claims the evidence supports, and does not support

Supported now:

* FABLE 3.0.0 installs from a wheel into a clean virtual environment, and
  `fable doctor` identifies the installation and the history-only mode.
* Historical experiments remain readable, exportable and importable with
  provenance on a machine with no GPU.
* The store migrates to schema 4 with a pre-migration backup, and integrity
  checks pass after import.
* Explanations cite the fields they used and mark absent evidence as absent.
* The 14 stored measurements can be described (including the 0.98x parity and
  the baseline-suspect exclusions) without changing any recorded number.

Not supported by any evidence gathered so far:

* A general speedup over PyTorch. The stored comparisons include regressions
  and parity, and three baselines are flagged suspect.
* Reproduction of the historical experiments on new hardware. The records
  lack model source, parameter shapes and kernel source hashes.
* Any GPU claim on this host. No CUDA device is visible; kernel execution,
  benchmarking and reproduction cannot run here.

---

## 5. Open items carried into the remaining work packages

| Item | Work package |
| --- | --- |
| Clean-machine install and API startup (CPU environment A) | WP2 |
| Golden workflow, with GPU-dependent stages marked NOT EXECUTED | WP3 |
| Benchmark integrity report; R1/R3 reruns require GPU | WP4 |
| Evidence and prediction integrity checklist | WP5 |
| Full database restore exercise (backup, restore to separate location, compare) | WP6 |
| Live dashboard walkthrough with screenshots | WP7 |
| Final documentation, presentation outline, release sign-off | WP8, WP9 |
| Real cross-machine reproduction on supported GPU hardware | requires GPU; stays open unless such hardware is available |
