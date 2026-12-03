# Hardware Compatibility

FABLE discovers the execution machine at runtime. Nothing below is inferred
from the device name; each entry is the result of a probe performed when the
backend starts (or when `/api/v1/system/hardware?refresh=true` is called).

Status vocabulary:

| Status | Meaning |
|--------|---------|
| **tested** | Exercised by the automated or real-device suite on the stated stack. |
| **expected** | Implemented and probes report the required capabilities, but no validated run has been recorded here. |
| **untested** | The runtime may be usable, but FABLE has no validated result. The UI says so and does not enable Triton. |
| **unsupported** | No implementation exists. FABLE refuses rather than emulating silently. |

## Device classes

| Device | PyTorch reference | Triton fused kernels | Status | Notes |
|--------|-------------------|----------------------|--------|-------|
| NVIDIA CUDA, Triton installed, kernel compiled in this process | yes | yes | **tested** on an NVIDIA CUDA host (exact model and versions are probe output, not documentation) | The selected device is the one with the most free memory unless pinned. |
| NVIDIA CUDA, Triton installed, no kernel compiled yet | yes | yes | **expected** | `compilation: installed_untested`; the first call compiles and its cost is reported separately. |
| NVIDIA CUDA, Triton missing | yes | no | **tested** (mocked scenario) | Plan falls back to `pytorch_cuda`; no fusion is claimed. |
| AMD ROCm | yes (PyTorch) | no | **untested** | `torch.cuda` semantics exist, but FABLE kernels are not validated. The plan selects `pytorch_cuda` and reports `triton_backend_untested`. |
| Intel XPU | yes (PyTorch, if the build supports it) | no | **unsupported for Triton** | `integrations.intel_xpu = not_implemented`. |
| Apple Silicon (MPS) | yes (PyTorch, if the build supports it) | no | **unsupported for Triton** | `integrations.apple_silicon = unsupported`. |
| CPU only | yes | no | **tested** | Analysis, FX capture, correctness checks and baseline timing work. No speedup is reported. |

## Precision compatibility

Precision support is probed per device with tiny real operations (a 2×2
matmul in the requested dtype). A precision is only listed when it produced
finite output; it is never enabled because the model name suggests it.

| Precision | Typical CUDA behavior | CPU behavior | FABLE behavior |
|-----------|----------------------|--------------|----------------|
| float32 | supported on all tested devices | supported | default for capture and reference |
| float16 | supported on tested CUDA devices | supported by torch CPU | used only if the probe reports it |
| bfloat16 | device-dependent; probed | supported by recent torch CPU | used only if the probe reports it |

If the requested precision is not supported by the selected device, the plan
returns `unsupported_precision` and either falls back to CPU (when the CPU
supports it) or refuses. Values are never silently cast.

## Memory

- Free memory is re-read on each probe (`mem_get_info`, CPU available RAM via
  `psutil` when installed).
- A workload must fit `free_bytes × FABLE_MEMORY_SAFETY` (default `0.85`).
- Workload size is never reduced to fit. The caller gets
  `insufficient_memory` with the required/free/budget bytes and a next action.
- If free memory is unknown, the plan proceeds with an explicit warning; it
  does not invent a number.

## Device selection

- `auto` picks the CUDA device with the most free memory, otherwise CPU.
- `cpu`, `cuda`, and `cuda:<index>` are validated against probed devices.
- Invalid selections return HTTP 400 (`invalid_device`) with the available
  candidates.
- The selection is a runtime override for the backend process. It applies to
  requests that do not pin a device; an explicit `cuda:<index>` still wins.
- Multi-GPU distribution is **not implemented**. `multi_device_parallel` is
  `false` in the capabilities response.

## What FABLE never claims

- A GPU is available because its name appears in source code or a config file.
- Fused execution on a device where Triton has not been validated.
- A speedup from a kernel that failed verification.
- A speedup measured on a different device than the one currently selected.
- CPU results as GPU results (or vice versa); the execution mode is attached to
  every benchmark and history record.
