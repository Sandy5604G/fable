# CPU-Only Deployment

FABLE is usable without any accelerator. Nothing in the backend requires CUDA
to start, and no page claims GPU execution when the host has none.

## What works

- Hardware and environment diagnostics (`/api/v1/system/*`).
- FX capture, AST analysis, IR construction and fusion decisions.
- Numerical verification of the PyTorch reference path.
- Baseline timing with `time.perf_counter` (labelled as CPU timing).
- Autotuning and benchmarking endpoints return a structured
  `cpu_reference` / `unsupported` result instead of a fused-kernel claim.
- The dashboard, history and stored experiments.

## What is unavailable

- Triton fused kernels (`triton_cuda`).
- Fused-vs-PyTorch speedups.
- CUDA-event timings.

`/api/v1/system/capabilities` reports:

```json
{
  "backends": {
    "triton_cuda": { "status": "unavailable" },
    "pytorch_cuda": { "status": "unavailable" },
    "pytorch_cpu": { "status": "available" }
  }
}
```

## Running

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -e .
pip install fastapi uvicorn pydantic psutil
python server.py
```

The Hardware page shows the CPU, available RAM and logical cores. The header
badge reads `selected: cpu`, and compiler optimization reports
`cpu_reference` with a note that no FABLE kernel was executed.

## Forcing CPU on a GPU machine

Use the Hardware page, `POST /api/v1/system/device/select {"device": "cpu"}`,
or set `FABLE_DEVICE=cpu`. A CPU run on a GPU host is still timed with
`perf_counter`; the GPU is not used for timing or execution.

## Honest expectations

CPU reference execution of an MLP is usually slower than the CUDA path and is
not the product FABLE optimizes for. The value of CPU mode is correctness,
analysis and reproducibility — not speed. The UI and API say this explicitly
instead of presenting CPU numbers as acceleration.

## Test suite on a CPU-only host

```bash
python -m pytest tests/test_hardware_scenarios.py tests/test_hardware_cache.py -q
```

Every probe is mocked, so the suite does not require a GPU. The real-device
suite is skipped unless `FABLE_REAL_GPU_TESTS=1`.
