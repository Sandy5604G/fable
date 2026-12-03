# Benchmark Methodology

Every number FABLE reports is produced by execution on the selected backend
device, with the method recorded alongside it. Nothing is estimated into a
benchmark field; when a value is unavailable it is `null`.

## What a record contains

A persisted benchmark (`GET /api/v1/benchmark/{id}`) includes:

| Field | Meaning |
| --- | --- |
| `backend` | `triton` or `pytorch` — which implementation was measured. |
| `device` | The device string used for execution (`auto`, `cpu`, `cuda`, or `cuda:<index>` when pinned). |
| `dims` | Concrete M/K/H/N of the measured workload. |
| `dtype` | Precision as requested and executed. |
| `config` | Kernel launch configuration (block sizes, warps, stages, strategy). |
| `warmup`, `reps` | Measurement plan that was actually run. |
| `stats` | `count`, `median_ms`, `mean_ms`, `min_ms`, `max_ms`, `p10_ms`, `p90_ms`, `p95_ms`, `stdev_ms`, `samples_ms`. |
| `compile_time_ms` | Kept for compatibility with earlier records. In `optimize_model` it holds the first call, which includes compilation; it is not a compile-only measurement. |
| `first_call_ms` | First-call latency including lazy initialization. |
| `peak_memory_bytes`, `memory_delta_bytes` | CUDA high-water mark and delta from before the run. |
| `environment` | Full software/hardware snapshot (below). |
| `correctness` (store records) | The verification result, or an explicit "not run". |

## Timing

**CUDA path.** Timings use `torch.cuda.Event` pairs, one pair per repetition,
with a single synchronize after all repetitions. This measures device work
rather than host launch overhead. If event timing fails or returns a
non-positive interval, the harness records a note and falls back to
wall-clock; the record says so.

**CPU path.** Timings use `time.perf_counter_ns`. The record carries the note
"CPU execution timed with time.perf_counter; no GPU timing is implied." CPU
numbers are never presented as GPU numbers and are not comparable with them.

The timing method is therefore inferable from `device`, not from a marketing
label.

## Warm-up and repetitions

* Defaults: 10 warm-up iterations, 30 measured repetitions
  (`FABLE_WARMUP`, `FABLE_REPS`, or per-request `warmup`/`reps`).
* Warm-up runs the function under test, no-op-free, and is applied to the
  baseline and the optimized implementation equally. There is no asymmetric
  warm-up that would advantage the fused kernel.
* Samples are kept (`samples_ms`) so the distribution can be inspected, not
  just the aggregate.
* `p95_ms` uses linear interpolation between order statistics. With a single
  repetition `stdev_ms` is 0 and the distribution cannot be characterized.

## Compilation, first call, and steady state

FABLE measures two costs, and keeps them apart:

1. **First call** — the first execution of an implementation. On the Triton path
   this includes compilation. FABLE does not separate the compile from the
   execution that follows, so there is no compile-only number.
2. **Steady state** — the warm, repeated measurements in `stats`, after the
   recorded warm-up.

Compile-only time and launch overhead are not measured. Records say so
explicitly (`compile_only_ms: null`, `launch_overhead_ms: null` with reasons)
rather than deriving one number from the other.

A speedup computed from steady-state medians answers "how fast does it run once
warm". It does not answer "how long until the first result". Do not substitute
one for the other, and do not fold the first call into a steady-state median.

## Correctness gating

A fused result is only reported as a success when numerical verification
passes. Verification compares the fused output against the PyTorch reference on
the same device and dtype using:

* `rtol`/`atol` from `fable/config.py`: float32 1e-4, float16 2e-2,
  bfloat16 3e-2.
* Reported metrics: max/mean absolute error, RMSE, max/mean relative error,
  cosine similarity, mismatched element count, NaN/Inf counts.
* `exact_equal` is reported separately. Bitwise identity is claimed only when
  `torch.equal` is true; tolerance-level agreement is reported as `allclose`,
  not as "0.0 error".
* A failed check is recorded as a failure. If a candidate is incorrect, its
  timing does not make the optimization successful, and the dashboard shows the
  failure rather than a green result.

Records where correctness was not run show `not run`; that is distinct from
"failed" and from "verified".

## Memory

On CUDA the harness empties the cache, resets peak statistics, records the
allocated baseline, runs, then reads `max_memory_allocated`. The delta is
reported as `memory_delta_bytes`. These are allocator observations, not driver
counters. Pre-flight capacity planning uses free memory × the safety fraction
(`FABLE_MEMORY_SAFETY`, default 0.85) and is reported separately as an estimate
in the execution plan.

## Environment snapshot

Every record embeds `fable.benchmark.environment/1`:

* torch version, CUDA build, HIP build, Triton version
* GPU name, device id, vendor, architecture, multiprocessor count, L2 size,
  total/free memory, compute capability
* driver version, CUDA availability, device count
* CPU name, logical cores, total RAM
* OS and release, Python version
* deployment mode and execution host (always `backend`)
* `installation_id` (one FABLE installation on one machine, persisted in
  `data/installation.json`) and `hardware_fingerprint` (a hash of hardware
  attributes only, so it is shared by installations on the same machine)

`revision: 2` marks the additive key set; the schema name is unchanged so
earlier records remain comparable field by field.

Two results are comparable only when these agree on device, backend, dtype and
software stack. A speedup from another GPU, driver or Triton version is not
evidence about this machine.

## Autotune cache validity

The tuning cache key includes the kernel, M/K/H/N, dtype, activation, gated
flag, and a device fingerprint: device id/name/vendor/compute capability,
driver version, Triton version, torch version, CUDA/HIP build. Schema changes
invalidate the file (`CACHE_SCHEMA`). Stale records from a foreign fingerprint
are discarded instead of reused. Consequently, a cache hit means "measured on
this environment", not "measured somewhere".

## Comparing baseline and optimized

* Both run on the same device, with the same inputs, dtype and warm-up plan.
* The baseline is PyTorch reference execution (`backend: "pytorch"`); the
  optimized result records `backend: "triton"` when a fused kernel ran.
* If the plan falls back (e.g. `pytorch_cuda` because Triton is unavailable or
  the vendor is untested), the record shows the backend that actually ran. A
  speedup is not computed against itself and no fusion is claimed.

## What FABLE will not do

* Report a benchmark that was not executed.
* Report a median from fewer samples than requested without saying so.
* Convert a workload to a smaller shape to make it fit, then quote its speedup.
* Mix a CPU baseline with a CUDA result, or time a CPU run with CUDA events.
* Reuse a tuning result from a different device or software stack.
* Present an estimate (roofline, occupancy, analytical bytes) as a measurement.

Estimates from the memory and occupancy analyzers are labelled as analytical.
They are useful for planning and are not benchmark results.

## Reproducing a measurement

```bash
# Same kernel, dimensions, dtype and config through the API
curl -X POST http://127.0.0.1:8000/api/execute \
  -H "Content-Type: application/json" \
  -d '{"workload": {"kernel": "fused_mlp", "M": 512, "K": 1024, "H": 2048, "N": 1024,
       "dtype": "float16", "gated": false, "warmup": 10, "reps": 30, "device": "auto"}}'

# Or through the CLI
python -m fable.cli benchmark --kernel fused_mlp \
  --M 512 --K 1024 --H 2048 --N 1024 --dtype float16
```

Compare the returned `environment` blocks before comparing timings.
