# Backend Matrix

FABLE separates four execution strategies. The planner
(`fable/hardware/compatibility.py::plan_execution`) chooses one and records the
reasons; the UI displays exactly that choice.

| Strategy | Backend | Requires | What is measured | What is not claimed |
|----------|---------|----------|------------------|---------------------|
| `triton_cuda` | Triton kernels | NVIDIA CUDA device + Triton installed + precision supported + memory fits | Kernel latency via CUDA events, baseline on the same device, correctness vs PyTorch | Nothing beyond the measured shape/device |
| `pytorch_cuda` | PyTorch on CUDA | CUDA device | PyTorch baseline latency; analysis remains available | No FABLE kernel execution, no speedup |
| `cpu_reference` | PyTorch on CPU | A working torch install | Wall-clock baseline (`perf_counter`), analysis, verification | No GPU timing, no fused execution |
| `analysis_only` | PyTorch (capture) | Nothing beyond torch | FX/AST capture, IR, fusion decision | No execution at all |
| `unsupported` | — | — | A structured error with a fallback and a next action | No result |

## Decision order

1. Resolve and validate the requested device (`auto` / `cpu` / `cuda` /
   `cuda:<index>`). Invalid requests return `invalid_device`.
2. If the request is analysis-only, stop with `analysis_only`.
3. If no usable accelerator is selected, use `cpu_reference`.
4. Check precision support on the selected device. Unsupported precision →
   CPU fallback when possible, otherwise `unsupported`.
5. Check the memory budget. `free_bytes × safety_fraction`. Too large →
   CPU fallback when possible, otherwise `unsupported`.
6. On CUDA:
   - Triton available and vendor validated → `triton_cuda`.
   - Vendor not validated → `pytorch_cuda` with `triton_backend_untested`.
   - Triton missing → `pytorch_cuda` with `triton_unavailable`.
7. Otherwise → `cpu_reference`.

## Backend availability responses

`GET /api/v1/system/capabilities` returns, per backend:

```json
{
  "triton_cuda": {
    "status": "available | untested | unavailable",
    "compilation": "verified | installed_untested | unavailable",
    "device": "<probed device id>",
    "reason": "human-readable, probe-derived"
  },
  "pytorch_cuda": { "...": "..." },
  "pytorch_cpu": { "...": "..." }
}
```

`status` describes whether the runtime can run the backend; `compilation`
describes whether a FABLE kernel has actually been compiled on this device in
this process. A device is never marked `available` because of its name.

## Integrations

| Integration | Status |
|-------------|--------|
| PyTorch CPU reference | available |
| Full-graph fusion | available on validated Triton CUDA |
| Partial graph execution | not implemented |
| Arbitrary user code execution | not implemented and intentional (AST analysis is static) |
| AMD ROCm Triton | untested |
| Apple Silicon Triton | unsupported |
| Intel XPU Triton | not implemented |
| vLLM adapter | experimental and unverified; success only if vLLM accepts the artifacts |
