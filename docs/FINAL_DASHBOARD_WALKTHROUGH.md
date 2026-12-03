# Dashboard walkthrough — FABLE 3.0.0

Work Package 7 of the Final Integration & Capstone Validation milestone.

Server: `python -m fable.cli serve --host 127.0.0.1 --port 8012`, real store
(14 experiments), production frontend build. Browser: in-app browser.
Screenshots are stored in `docs/captures/final/` and were taken from this
running instance, not staged.

---

## 1. Pages visited

| Page | Route | State shown | Screenshot |
| --- | --- | --- | --- |
| Overview | `/` | full real store: 14 experiments, 1 evidence-free run, CPU badge, 0.98x parity in recent runs, research status with 3 baseline-suspect exclusions, CPU-only notice, "What is actually implemented" | `01-overview.png` |
| Hardware & Environment | `/hardware` | probed CPU and software; GPU fields unavailable rather than guessed | `02-hardware.png` |
| Why It Won or Lost | `/why?experiment=12` | parity 0.99x headline, cause groups (0 verified / 2 inferred / 1 suspected / 12 unknown), counter-tests not run, data-quality and reproducibility blocks | `03-why-experiment-12.png` |
| Experiment Atlas | `/atlas` | matched 14 of 14, 0 excluded, filters, table with flagged baselines visible, read-only notice | `04-atlas.png` |
| Failure Library | `/failures` | category counts and evidence gaps over real records | `05-failures.png` |
| Prediction Lab | `/predictions` | 0 registered / 0 evaluated; accuracy "unavailable" with the insufficient-sample note; exclusion reasons listed | `06-predictions.png` |
| Impact Explorer | `/impact` | candidates with refused experiments and reasons (baseline-suspect #11 refused explicitly) | `07-impact.png` |
| History | `/history` | 14 persisted experiments with execution mode and strategy | `08-history.png` |
| Compiler Studio | `/compiler` | CPU badge, "No CUDA device passed probing; CPU PyTorch execution selected", template and dims inputs, no analysis yet state | `09-compiler.png` |
| Why, unknown id | `/why?experiment=999` | falls back to the experiment picker; no crash, no fabricated record | checked in session (no screenshot) |

## 2. Experiment identity flow

Atlas row 12 → `/why?experiment=12` shows the same id, shape (8×2048×2048×1024),
strategy (block_pipeline) and ratio (0.99x) as the Atlas row and the API
detail. The Impact Explorer lists 12 as usable (ratio 0.992). History lists 12
with the same strategy. The id is stable across the dashboard, the API, the
manifest and the archive member `experiments/000012.json`.

## 3. Execution-host honesty

* Every page header shows the backend's `cpu` badge; the browser's GPU is
  never queried.
* Hardware & Environment shows the probed backend machine; unknown GPU values
  stay unavailable.
* Compiler Studio states that no CUDA device passed probing and that CPU
  PyTorch execution was selected.
* The Overview notice says no GPU measurements can be produced on this
  installation and that historical results were measured on a different
  hardware profile.

## 4. Console and network

No console messages (errors or warnings) were recorded during the walkthrough.
All required API calls returned 200; the Impact report POST used a valid
payload after the empty-body 422 was observed once (client error, expected
validation, shown as a validation message).

## 5. Not exercised

* Backend-error states (server stopped mid-page, 500 responses).
* Partial-data states were visible only in the sense of missing evidence in
  stored records; no synthetic partial payload was injected.
* Loading states were too brief to capture on localhost.
* Settings/About pages were not screenshotted this milestone.
