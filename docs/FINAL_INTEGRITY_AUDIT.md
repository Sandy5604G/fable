# Evidence and prediction integrity audit — FABLE 3.0.0

Work Package 5 of the Final Integration & Capstone Validation milestone.
Scope: the explanation pipeline and the prediction evaluation rules, checked
against their implementation and against the real store (14 experiments,
0 evidence rows, 0 predictions, 0 evaluations).

---

## 1. Explanation integrity checklist

| # | Rule | Implemented at | Check performed | Result on real data |
| --- | --- | --- | --- | --- |
| E1 | A verified cause requires the evidence rows that support it | `fable/explanation/validate.py` (evidence requirements) | Unit tests: `test_phase3_explanation` (25 pass), `test_explanation_contract` (27 pass) | 0 verified causes across records 7, 8, 11, 12, 14 — consistent with 0 evidence rows in the store |
| E2 | An inferred cause must show its derivation | `fable/explanation/analyzers/`, `comparison.py` | Reviewed output of `explain 12` | 2 inferred causes (`intermediate_traffic` among them), each carrying its calculation; no inference presented as measurement |
| E3 | A suspected cause must list missing evidence and an unexecuted counter-test | `counter_tests.py`, `why.py` (`_cause_summary`) | `explain 12` output | 1 suspected cause; every counter-test carries `status: not_run`, `executed: false`; "counter-tests executed: 0" |
| E4 | Unknown remains unknown | `classifier.py`, `STATUS_ORDER` in `why.py` | `explain 12` output | 12 causes stay `unknown`; the headline states "No cause is verified for this record" |
| E5 | Failed correctness prevents a performance verdict | `verdict.py`, gated by correctness in `engine.py` | Unit tests in `test_phase3_explanation` | Not demonstrable on real data: all 14 records store `allclose: true`; no failed record exists |
| E6 | An anomalous baseline produces an inconclusive comparison | baseline-suspect flag; `verdict.py` | `explain 7`, `explain 8`, `explain 11`; `/api/impact/candidates` | All three headlines state "the baseline is flagged anomalous … this record makes no performance claim". Impact refuses #11 with the flag as the reason |
| E7 | Ratios use eligible steady-state measurements | `fable/benchmark/`, `comparison.py` | Reviewed stored `result` blocks | Each record stores baseline/candidate medians and comparison class separately from compile and first-call timings |
| E8 | First-call timing is not labelled compile-only | benchmark harness timing semantics | Reviewed [BENCHMARK_METHODOLOGY.md](BENCHMARK_METHODOLOGY.md) and stored fields (`compile_time_ms`, first-call, steady state) | Historical records store compile time separately; no record labels a first-call figure as compile time |
| E9 | Resource metadata is not attributed to a configuration without verified correspondence | explanation rules for resource causes | Reviewed cause assembly | No resource/occupancy cause appears as verified in the store; 0 evidence rows make such correspondence unavailable |
| E10 | A record that cannot produce a valid explanation is refused, not embellished | `validate.py` raises `ExplanationError` | Found during WP3: `explain 5` (autotune kind) and `explain 6` (empty causes) crashed with a traceback | Fixed in the CLI: both now return `explanation unavailable - <reason>`, exit 2; `--json` returns `{"available": false, "reason": …}` (same shape the API already used). Regression test added |

## 2. Prediction integrity checklist

| # | Rule | Implemented at | Check performed | Result |
| --- | --- | --- | --- | --- |
| P1 | Only pre-run predictions count toward accuracy | `fable/prediction/metrics.py:74` (`pre_run` scorable set) | Unit tests: `test_phase4_prediction` (36 pass) | Mechanism verified; no real prediction has ever been registered |
| P2 | Post-hoc predictions are excluded from accuracy | `metrics.py:76`, exclusion reasons list `metrics.py:108` | Unit tests | Verified in tests; real count 0 |
| P3 | Timing-unverified predictions are excluded | `metrics.py:77` | Unit tests | Verified in tests; real count 0 |
| P4 | Uncertain predictions count as abstentions | `metrics.py` exclusion reasons | Unit tests | Verified in tests; real count 0 |
| P5 | Accuracy is reported unavailable when the sample is insufficient | API `/api/research/predictions` | Live call on this host | Reports registered 0, evaluated 0, accuracy `unavailable` with the insufficient-sample note |
| P6 | Predictions are preserved through export/import | `repro/archive.py` | Phase 8 tests and roundtrip | No prediction exists in the real store; the archive path for predictions is unit-tested and refuses orphan evaluations |

## 3. Findings

1. **Defect found and fixed:** `fable explain` crashed on record kinds and
   records for which the explanation layer correctly refuses. The refusal was
   already modelled in the API; the CLI now matches it. This strengthens
   integrity rather than changing it.
2. **Real-data limitation:** the store has no evidence rows and no predictions,
   so E1, E5 and all P rules are verified by code review and unit tests, not by
   stored examples. The historical records predate the evidence contract. This
   is reported as an evidence boundary, not papered over.
3. **No fabricated causes:** in every real record inspected, causes that could
   not be supported stayed `unknown`, and counter-tests stayed `not_run`.

## 4. Not performed

* No explanation was regenerated with different rules to test sensitivity.
* No prediction was registered against a real upcoming experiment, because no
  eligible GPU experiment can be executed on this host.
* E5 (failed correctness) has no historical instance; it remains covered by
  tests only.
