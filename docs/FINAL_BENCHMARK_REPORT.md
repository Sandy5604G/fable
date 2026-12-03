# Final benchmark report — FABLE 3.0.0

Work Package 4 of the Final Integration & Capstone Validation milestone.

**These are reported measurements from records already in the store.** They
were produced on an NVIDIA GeForce RTX 2050 (compute capability 8.6, torch
2.9.1+cu128, Triton 3.9.0) in earlier phases, as each record's environment
block states. They were **not re-measured in this milestone**: the validation
host has no CUDA device, so the repeat-benchmark requirement is NOT PERFORMED.

FABLE does not currently establish a general performance advantage over
PyTorch. Nothing in this report supports one; the eligible results are losses
or parity.

---

## 1. Candidate set and exclusions

| Experiment | Kind | Dims (M, K, H, N) | Dtype | Ratio (candidate/baseline) | Eligibility |
| --- | --- | --- | --- | --- | --- |
| 14 | optimize | 8, 2048, 2048, 1024 | float32 | 0.980 | eligible |
| 13 | optimize | 8, 2048, 2048, 1024 | float32 | 0.953 | eligible |
| 12 | optimize | 8, 2048, 2048, 1024 | float32 | 0.991 | eligible |
| 11 | optimize | 8, 2048, 2048, 1024 | float32 | 8.997 | excluded: baseline_suspect (baseline 11.8x group median) |
| 10 | optimize | 64, 2048, 2048, 1024 | float32 | 0.925 | eligible |
| 9 | optimize | 64, 2048, 2048, 1024 | float32 | 0.829 | eligible |
| 8 | optimize | 8, 2048, 2048, 1024 | float32 | 23.648 | excluded: baseline_suspect (11.9x group median) |
| 7 | optimize | 8, 2048, 2048, 1024 | float32 | 23.231 | excluded: baseline_suspect (11.8x group median) |
| 6 | optimize | 4, 2048, 2048, 1024 | float32 | 0.270 | eligible |
| 5 | autotune | 64, 256, —, 256 | float16 | 1.875 | different record kind (tuning sweep), not an optimize comparison |
| 4 | benchmark | 64, 256, 512, 256 | float16 | 1.575 | kernel benchmark record, not an optimize comparison |
| 3 | optimize | 8, 2048, 2048, 1024 | float32 | 0.120 | eligible |
| 2 | optimize | 8, 2048, 2048, 1024 | float32 | 0.200 | eligible |
| 1 | optimize | 8, 512, 512, 256 | float32 | 0.954 | eligible |

Exclusion rules are the store's own: the three baseline-suspect records keep
their original numbers and are excluded from default aggregates; the
autotune and benchmark records measure something other than a full-model
optimize comparison and are listed separately.

## 2. Eligible optimize results

n = 9. Median ratio **0.925x**, range **0.120x – 0.991x**. Every eligible
record is below 1.0: the fused path is slower than the PyTorch baseline on
these workloads as recorded.

The two near-parity records (12: 0.991x, 14: 0.980x) are described by the
explanation layer as parity, not wins. The 0.98x result remains a regression.

## 3. Requested repeat benchmarks

| Target | Stored equivalent | Status |
| --- | --- | --- |
| R1: M=8, K=2048, H=2048, N=1024 | experiments 7, 8, 11, 12, 13, 14 | NOT PERFORMED in this milestone — no CUDA device on the validation host. Stored results above are what exist |
| R3: M=512, K=2048, H=2048, N=1024 | no stored record at M=512 | NOT PERFORMED; the store contains no measurement for this shape, and none was invented |

Repeat measurement requires a supported NVIDIA GPU host with Triton. The
procedure is documented in [BENCHMARK_METHODOLOGY.md](BENCHMARK_METHODOLOGY.md)
and implemented by the optimize/benchmark commands; `fable doctor --strict`
will exit non-zero there only if execution is genuinely unavailable.

## 4. Integrity notes carried from the records

* All 14 records pass numerical correctness as stored (`allclose: true`;
  rtol 1e-4 for float32, 2e-2 for float16). No record has a failed
  correctness gate.
* The three excluded records (7, 8, 11) share a 4.00–4.02 ms baseline against
  a 0.339 ms group median for the same shape — an 11.8–11.9x anomaly. Their
  ratios (23x, 23x, 9x) are exactly what that anomalous baseline produces;
  they are not evidence of a real speedup.
* Environment records for the historical runs predate the fingerprint and
  installation-id fields, so they cannot be tied to a hardware fingerprint.
  Reproduction of these records returns `insufficient_evidence` for that and
  the missing model-source fields.
* First-call and steady-state timings are stored separately; the ratios above
  come from the recorded comparison medians, not from compile time.
