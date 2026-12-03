# Hardware Independence Audit

Scope: the runtime package (`fable/`), API, CLI, SDK and dashboard. `legacy/`,
`kernels/`, `config.json` and the old root scripts are explicitly out of scope:
they are not imported by the current package and are not a source of runtime
capabilities.

Legend:

- **Fixed** — the assumption was removed and replaced by a runtime probe.
- **Guarded** — the assumption is a deliberate backend constraint and the code
  now refuses or downgrades honestly when it does not hold.
- **Documented** — retained by design, with an explicit note and no claim made.

## Findings

| # | Location | Static assumption | Risk | Correction | Status / test |
|---|----------|-------------------|------|------------|---------------|
| 1 | `fable/compiler/codegen.py` (`__main__` self-check) | The exported standalone kernel's demo created tensors with a literal `"cuda"` index and printed no device identity. | The generated file implied a fixed device and could be read as a portability claim. | The demo now refuses explicitly without CUDA, uses `torch.cuda.current_device()`, allocates on that device, synchronizes on it and prints the probed device name. Export is only reachable after a real Triton execution. | Fixed; export smoke test |
| 2 | `fable/analysis/roofline.py:20` | Peak compute was modelled for any torch CUDA device using vendor-neutral assumptions. | Reporting a compute-bound roofline for AMD/Intel/Apple hardware that FABLE has never validated. | Non-NVIDIA vendors now return `not_modelled`; the 2× tensor-core assumption was removed. Bandwidth stays analytical with explicit assumptions. | Fixed |
| 3 | `fable/analysis/occupancy.py:43-55` | A shared-memory limit is always available; an earlier version fell back to 48 KiB. | Inventing a hardware limit and marking infeasible/feasible incorrectly. | `shared_memory_limit()` returns `None`; `occupancy_report()` and `feasibility()` report `unknown`; the search space skips pruning when the limit is unknown. | Fixed; `tests/test_hardware_scenarios.py::test_unknown_shared_memory_limit_is_not_invented` |
| 4 | `fable/kernels/triton_ops.py:41` | `torch.cuda.is_available()` implies Triton kernels can run. | ROCm exposes `torch.cuda` semantics; claiming fused execution on an unvalidated vendor. | Kernel-level guard stays as a precondition. Capability planning gates Triton on the probed vendor (`fable/hardware/compatibility.py:43-62`). Non-NVIDIA is `untested`. | Fixed; scenario test 5 |
| 5 | `fable/core/device.py:46-...` | Legacy `is_cuda_available()` returns true for any CUDA-compatible runtime. | Callers could interpret it as "Triton ready". | The facade keeps the function for compatibility but capability claims now come from `fable/hardware` (`triton_status`, vendor gating). | Guarded; scenario test 5 |
| 6 | `fable/api/routes/system.py:24-45` | `/api/health` reported raw `cuda_available` and `execution_mode = selected.device_type`. | A GPU host with no Triton looked like "CUDA execution", and a CPU-selected run could be described as GPU execution. | `execution_mode` is derived from capability status: `triton_cuda`, `pytorch_cuda` or `cpu_reference`. | Fixed; API smoke test |
| 7 | `fable/api/routes/system.py` (`/capabilities`, formerly line 120) | `triton_cuda_kernels: available` whenever Triton and any CUDA device existed. | Vendor-blind claim of fused execution. | Reads `snapshot.capabilities["backends"]["triton_cuda"]["status"]` (`available`/`untested`/`unavailable`). | Fixed; v1 smoke test |
| 8 | `fable/engine.py:235-247` | `_time_first_call` used CUDA events whenever any GPU was present, regardless of the selected device. | A CPU-selected optimization on a GPU host could be timed with GPU events, producing meaningless numbers. | The helper takes the selected device and only uses CUDA events when it starts with `cuda`. The first-call time is recorded separately from steady-state latency. | Fixed; CPU/GPU pipeline smoke tests |
| 9 | `fable/inference/qwen.py:136-...` | Earlier versions moved the model to `cuda` unconditionally. | Crash or false status on CPU-only hosts. | The model is placed on `resolve_device(None)` (override-aware), the status reports the actual device, and a CPU note is attached. | Fixed |
| 10 | `fable/capture/fx_capture.py:462` | Moves captured tensors to CUDA when requested. | None — it checks availability and the requested device. | No change. | Documented |
| 11 | `fable/benchmark/harness.py` | Results carried device and versions but not an explicit backend, dims, dtype, config or first-call time. | Consumers had to infer the backend from labels; compile and first-call cost could be conflated. | `BenchmarkResult` now records `backend`, `dims`, `dtype`, `config`, `first_call_ms`, `compile_time_ms` and the environment snapshot. | Fixed; metadata smoke test |
| 12 | `fable/optimizer/cache.py` | Cache keys were blind to device, driver and library versions. | Reusing a tuning result from another GPU or Triton version and reporting an invalid speedup. | Schema 2 keys include a runtime fingerprint (device id/name/vendor/CC, driver, Triton, torch, CUDA/HIP builds); `invalidate_stale()` drops foreign records. | Fixed; `tests/test_hardware_cache.py` |
| 13 | `fable/hardware/detector.py:100-110` | Vendor is inferred from runtime metadata (`torch.version.cuda` / `hip` / `xpu`). | A CUDA-compatible shim could be labelled NVIDIA. | Vendor comes from runtime metadata, never from a device name; when metadata is absent the vendor stays `None` and Triton is not treated as validated. | Documented |
| 14 | `fable/config.py:53-60` | API dimension limits default to 8192. | These are safety limits, not hardware facts; on small devices they are still too large. | Limits stay configurable (`FABLE_MAX_M/K/H/N`, `FABLE_MAX_BATCH/SEQ`); actual feasibility is decided by the memory plan (`plan_execution`), which uses probed free memory and the safety fraction. | Documented |
| 15 | `frontend/src/App.tsx` (former status line) | The header stripped the `"NVIDIA "` prefix and the nav said "GPU Monitor". | A static vendor assumption in the UI, and a page name implying a GPU is always present. | The header shows the snapshot-selected device name verbatim; "GPU Monitor" became "Runtime Monitor"; a Hardware & Environment page was added. | Fixed; `npm run build` |
| 16 | `frontend/src/pages/Compiler.tsx` | No device selection and no execution-plan surface. | Users could not tell which backend would run, or why optimization was skipped. | Device selector (only probed devices), execution-plan panel with mode/strategies/reasons/errors, and honest "no kernel executed" wording. | Fixed; `npm run build` |
| 17 | `frontend/src/pages/History.tsx` | Baseline-only runs rendered a red "verified: no" and implied a speedup column value. | A reference-only run looked like a failed optimization. | Correctness shows "not run"; execution mode is a column; expanded rows show mode and device. | Fixed |
| 18 | `config.json` | Contained a fixed GPU model name, a literal `target_speedup` and a hardcoded `device`. | Could be mistaken for runtime capability configuration. | Not imported by the package (only `legacy/old_fable/utils/config.py` reads it). Hardware keys were removed; the file now holds no device model and the runtime never reads it. | Fixed |
| 19 | `fable/api/schemas.py` (request guard), `fable/inference/qwen.py`, `fable/api/routes/chat.py`, `fable/api/jobs.py` | User-facing text asserted a fixed per-request size and a specific device capacity in errors and advice. | A static capacity claim embedded in errors and advice, wrong on every other machine. | The guard uses configurable `FABLE_MAX_WORKLOAD_BYTES` and names the configured limit; notes advise freeing memory on the selected device without a capacity claim. | Fixed |
| 20 | `fable/api/schemas.py`, `fable/api/routes/v1.py` | M/K/H/N caps of 16384, batch 4096, seq 8192 and plan bounds were literals. | Fixed request limits irrespective of deployment policy. | All bounds read `settings.api_*` (`FABLE_MAX_M/K/H/N`, `FABLE_MAX_BATCH/SEQ`); defaults remain, but they are configuration, not hardware facts. | Fixed |
| 21 | `fable/api/jobs.py` | Background job failures exposed only `"Type: message"`. | No error code, fallback or next action for compile/correctness/memory failures. | `classify_error()` maps exceptions to structured codes (`kernel_compilation_failed`, `correctness_failed`, `insufficient_memory`, `benchmark_timeout`, `invalid_configuration`, `backend_unavailable`, `optimization_failed`, `internal_error`) with a suggested action, exposed as `error_code` / `error_detail`. | Fixed; `tests/test_hardware_scenarios.py` |
| 22 | `fable/hardware/compatibility.py` | A CUDA build with no visible device was only reported as "no accelerator". | Could not distinguish a CPU-only install from a driver/visibility failure. | Adds the `cuda_unavailable` issue when `torch_cuda_build` is set but `cuda_available` is false, with a driver/`CUDA_VISIBLE_DEVICES` action. | Fixed; scenario test |

## Assumptions that remain, deliberately

- **FABLE's Triton kernels are validated on NVIDIA CUDA only.** This is a
  statement about tested coverage, not about what the code might do elsewhere.
  Non-NVIDIA CUDA runtimes are reported as `untested` and are executed through
  PyTorch, not Triton.
- **One device per workload.** FABLE does not shard a workload across GPUs;
  `device_selection.multi_device_parallel` is `false`.
- **CPU execution is PyTorch reference execution**, not a compiled FABLE
  kernel. Metrics on CPU are wall-clock (`perf_counter`), not CUDA events.
- **Analytical models** (roofline, occupancy) are labelled as estimates and are
  not presented as measurements.
- **Device architecture name is reported as unknown** on CUDA: PyTorch exposes
  compute capability, not the marketing architecture name. FABLE does not map
  capability numbers to architecture names, because that mapping is a static
  table that goes stale.
- **Tensor Core availability and CPU numerical-library detection are not
  probed.** PyTorch does not expose them reliably; no field is invented for
  either. Capability decisions use precision probes and device/vendor metadata.

## Reproducing the audit

```bash
# Static assumptions still present in the package
rg -n 'cuda:[0-9]+|"cuda"|NVIDIA|torch\.cuda\.is_available' fable --glob '!**/__pycache__/**'

# Hardware scenario suite (mocked; passes without CUDA)
python -m pytest tests/test_hardware_scenarios.py tests/test_hardware_cache.py -q

# Optional real-device checks
FABLE_REAL_GPU_TESTS=1 python -m pytest tests/test_hardware_integration.py -q
```
