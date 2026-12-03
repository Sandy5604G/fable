# Troubleshooting

Start with the probe output, not with assumptions:

```bash
python -m fable.cli info
curl http://127.0.0.1:8000/api/v1/system/hardware
curl http://127.0.0.1:8000/api/v1/system/capabilities
```

A `null` field means "not detected", not "zero" and not "default". FABLE
prefers an unknown value over a plausible wrong one. The dashboard renders
those as `—`.

## Execution plan errors

When FABLE cannot run the requested strategy, the execution plan carries a
structured `error` object with `code`, `message`, `fallback`,
`fallback_available` and `suggested_action`. The same object appears in the
Compiler page and in `POST /api/v1/compiler/*` responses.

| Code | Meaning | What to do |
| --- | --- | --- |
| `invalid_device` | Requested device was not among the probed devices, or a CUDA device that does not exist. | Use `auto`, `cpu`, or a `cuda:<i>` from `/api/v1/system/devices`. FABLE does not substitute. |
| `invalid_precision` | dtype is not one of `float32`, `float16`, `bfloat16`. | Correct the request. |
| `unsupported_precision` | The requested dtype failed the on-device probe. | Choose a probed precision, or accept the reported CPU fallback. No silent conversion occurs. |
| `insufficient_memory` | Estimated working set exceeds the free-memory budget (free × `FABLE_MEMORY_SAFETY`, default 0.85). | Reduce M/K/H/N or batch, free device memory, or select another device. |
| `triton_unavailable` | CUDA device present, Triton not installed. | Install `triton` / `triton-windows`, then re-probe. PyTorch CUDA execution is still available. |
| `triton_backend_untested` | Triton installed, but the device vendor is not a validated backend (e.g. ROCm exposing `torch.cuda`). | Do not expect fused execution. Run the real-GPU integration suite before trusting Triton on that vendor. |

If `fallback_available` is `true`, the fallback that is named is implemented and
was selected. If the plan mode is `unsupported`, nothing will execute.

## Background job errors

`GET /api/v1/compiler/jobs/{job_id}` (and the legacy `/api/jobs/{job_id}`) reports
failures with `error`, plus `error_code` and `error_detail`
(`message`, `exception`, `fallback_available`, `fallback`, `suggested_action`):

| Code | Meaning |
| --- | --- |
| `backend_unavailable` | Selected device/backend cannot run the request. |
| `kernel_compilation_failed` | Triton rejected the candidate configuration. |
| `correctness_failed` | The fused output did not pass numerical verification. |
| `insufficient_memory` | Allocation failed on the selected device. |
| `benchmark_timeout` | The measurement stage exceeded its budget. |
| `invalid_configuration` | Request dimensions, dtype or configuration are invalid. |
| `optimization_failed` | A FABLE pipeline stage failed; the message names it. |
| `internal_error` | Unexpected failure; inspect the server log. |

The traceback is recorded server-side. A failed job never returns a success
result or a speedup.

## Hardware issues (`snapshot.issues`)

| Code | Severity | Meaning |
| --- | --- | --- |
| `no_accelerator` | info | No CUDA device detected. Analysis and CPU reference still work. |
| `device_selection_failed` | error | CUDA devices exist but selection produced none. Check the override and `/api/v1/system/devices`. |
| `triton_unavailable` | error | CUDA device present, Triton missing. |
| `triton_untested` | info | Triton installed; no FABLE kernel has compiled in this process yet. Status becomes `verified` after a compile. |
| `memory_unknown` | warning | Free memory could not be queried. Plans cannot pre-check capacity. |

## "Triton backend untested" on a working GPU

`triton_status` starts at `installed_untested` and becomes `verified` only when
`last_compiled_metadata()` reports a real compile. Compile a kernel (Kernel Lab
or `python -m fable.cli verify --kernel fused_mlp ...`) and re-check. This is a
deliberate distinction: installed is not the same as working.

If it never becomes verified, inspect the compile error shown by the job —
FABLE surfaces it instead of retrying with a hidden fallback.

## "No CUDA device" although a GPU exists

Check, in order:

1. `nvidia-smi` sees the GPU.
2. `python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())"`
   — a CPU-only wheel reports `None` for `torch.version.cuda`.
3. The process is the same interpreter/container that has GPU access
   (`--gpus all` for containers).
4. WSL2: the Windows driver plus WSL CUDA support must be installed.

A GPU name appearing in source code or documentation is never treated as
evidence of availability.

## Dashboard shows CPU when I have a GPU

* Check `selection.selected_device` and `selection.reason` in
  `/api/v1/system/hardware`.
* A device override made in the UI (or via `POST /api/v1/system/device/select`)
  persists for the process and wins over `auto`. Use "Reset to auto" in the
  Hardware page.
* `FABLE_DEVICE=cpu` in the environment forces CPU. Unset it and restart.
* An explicit `cuda:<i>` in a request always wins over the override.

## CPU execution is very slow

Expected. `cpu_reference` runs the PyTorch reference path; it is not a Triton
kernel and no fusion is applied. The dashboard labels CPU timings as
`perf_counter` measurements. CPU results are correct-by-definition references,
not performance claims.

## Workload rejected as too large

`insufficient_memory` uses the free memory reported at plan time and the safety
fraction. It is a pre-flight check, not a guarantee: another process can consume
memory after planning. In that case the allocation fails and is reported; FABLE
does not shrink the workload to make it fit. Raise `FABLE_MAX_M/K/N` only if
you understand the request-size limits configured for the API (defaults 8192).

## Mixed device execution

FABLE does not mix devices. The plan selects one device; baseline and fused
measurements run on that device. If you see a CPU baseline next to a CUDA
optimized result, that is a bug in the request, not a supported mode — report
it rather than interpreting the speedup.

## Timings look wrong

* The first call includes compilation. FABLE reports `compile_time_ms` and
  `first_call_ms` separately from steady-state statistics. Use the steady-state
  median for comparisons.
* CPU timings use `time.perf_counter`; GPU timings use CUDA events. Do not
  compare across execution modes.
* Warm-up is applied to baseline and optimized implementations alike.
* See [BENCHMARK_METHODOLOGY.md](BENCHMARK_METHODOLOGY.md).

## Frontend

**Blank page / 404 after cloning** — build the dashboard: `cd frontend && npm
install && npm run build`. Without `frontend/dist`, `/` returns a JSON message
telling you to build it, and the API still works.

**Old UI after code changes** — rebuild the frontend; FastAPI serves the static
`dist` directory. Use `FABLE_RELOAD=1` for backend auto-reload during
development.

**Dev server CORS** — the API allows `localhost:5173` and `localhost:8000`. A
different origin must be added to the allow-list in `fable/api/app.py`.

## Errors when installing

* `No module named triton` on Windows — install `triton-windows`.
* `torch.cuda.is_available()` is `False` — CPU-only wheel or driver mismatch.
  Reinstall the CUDA wheel matching the driver.
* `pynvml` missing — only affects driver version reporting; the field stays
  `null`. `nvidia-smi` is used as a fallback when present.
* `psutil` missing — physical cores and system RAM stay unknown; add `psutil`
  for full CPU reporting.

## Tests

```bash
python -m pytest tests/test_hardware_scenarios.py tests/test_hardware_cache.py -q
FABLE_REAL_GPU_TESTS=1 python -m pytest tests/test_hardware_integration.py -q
```

The scenario suite runs anywhere, including CPU-only machines. The integration
suite requires a real CUDA device and Triton and is skipped otherwise by design.

## Reporting a problem

Include: the output of `/api/v1/system/hardware`, the failing request body, the
execution plan (mode, selected device, error code) and the job output. Without
the plan, a speedup or failure cannot be attributed to a backend.
