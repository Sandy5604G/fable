# Capstone presentation outline — FABLE 3.0.0

Work Package 8 of the Final Integration & Capstone Validation milestone.

The presentation argues from evidence, not feature count. The through-line:

**FABLE is a system for investigating, measuring and explaining kernel
optimisation — not a system that has already demonstrated universal kernel
speedups.**

That statement is the conclusion, and slide 11 must earn it with the stored
numbers, including the losses.

---

## 1. Slide outline (12 slides)

| # | Slide | Content | Source |
| --- | --- | --- | --- |
| 1 | FABLE: Kernel Analysis, Fusion, Autotuning and Benchmarking | Title, version 3.0.0, the honesty statement | README |
| 2 | Problem: kernel optimisation is hard to measure and explain | Why "it got faster" is not a result; baseline anomalies, compile vs steady-state, environment drift | docs/BENCHMARK_METHODOLOGY.md |
| 3 | System architecture | capture → analysis → IR → compiler → kernels → correctness → benchmark; store; dashboard; CLI; repro layer | README architecture, DEVELOPER_GUIDE |
| 4 | PyTorch capture and pattern detection | FX capture, shape propagation, linear-GELU-linear detection, explicit fusion decision with reasons | Compiler Studio screenshot; analyze output |
| 5 | Triton kernel strategies | block pipeline vs single kernel, autotune search, device-fingerprinted cache | Kernel Lab / Autotuning pages |
| 6 | Correctness and benchmarking methodology | tolerance gate, compile/first-call/steady-state separation, medians and dispersion | BENCHMARK_METHODOLOGY.md |
| 7 | Why It Won or Lost — the signature feature | verdict, verified/inferred/suspected/unknown, counter-tests not run, data-quality labels | 03-why-experiment-12.png |
| 8 | Prediction and Research Intelligence | pre-run vs post-hoc exclusion, accuracy withheld on small samples, Atlas, Failure Library | 04–06 screenshots |
| 9 | Impact Explorer | calculated vs projected, assumptions and limitations, regression reported as regression | 07-impact screenshot; live simulate result (0.9804x, regression true) |
| 10 | Reproducibility and distribution | wheel install, doctor modes, manifest with `missing` list, archive hashes, restore exercise, outcome classes | FINAL_VALIDATION_MATRIX.md, FINAL_REPRODUCIBILITY_REPORT.md |
| 11 | Actual experimental results | nine eligible optimize ratios, median 0.925x, range 0.12–0.99x, three excluded baseline suspects, parity records called parity | FINAL_BENCHMARK_REPORT.md |
| 12 | Limitations, validation boundaries and future work | no GPU on validation host, legacy records not reproducible, cross-machine reproduction not performed, GPU rerun plan | this milestone's reports |

## 2. Demonstration (5–10 minutes, CPU-host version)

| Time | Segment | What is shown |
| --- | --- | --- |
| 1 min | Problem and architecture | slide 3, Overview page |
| 2 min | Capture, analyse, plan | Compiler Studio with `gelu_mlp`, analyze result, explicit `no_fusion` reason on this host |
| 2 min | Why It Won or Lost | `/why?experiment=12`: parity headline, cause groups, counter-tests not run |
| 1 min | Atlas and Failure Library | filters over 14 records, flagged baselines visible |
| 1 min | Impact Explorer | simulate from experiment 14, show `regression: true`, build the report |
| 1 min | Reproducibility and diagnostics | `fable doctor`, `fable export`, archive manifest with `missing` fields |
| 1 min | Results and limitations | slide 11 numbers, then slide 12 boundaries |

If a GPU host is available for the live demo, replace the 2-minute analyse
segment with compile → verify → benchmark, and keep the rest identical. If
not, say plainly which stages cannot execute live; do not narrate around it.

## 3. Questions to be ready for

1. *"Is it faster than PyTorch?"* — No general advantage. Nine eligible stored
   ratios are all below 1.0; the 23x figures come from flagged baselines and
   are excluded.
2. *"Why trust the explanations?"* — Verified causes require evidence rows;
   this history has none, so the records honestly show inferred/suspected/
   unknown and mark counter-tests not run.
3. *"Can someone else reproduce it?"* — New runs record model source, parameter
   shapes and kernel hashes in an exportable manifest; legacy records cannot
   and report `insufficient_evidence`.
4. *"What did you not validate?"* — GPU execution on this host, cross-machine
   reproduction, prediction accuracy on real data, and interrupted-write
   recovery. All listed in the release checklist.
