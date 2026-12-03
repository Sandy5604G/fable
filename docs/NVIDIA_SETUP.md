# NVIDIA GPU Setup

FABLE does not assume any NVIDIA SKU, memory size, CUDA version or compute
capability. Everything below describes how to make the machine's real values
visible to FABLE; the values themselves are discovered at runtime.

Status vocabulary used in this document:

| Status | Meaning |
| --- | --- |
| **Tested** | Executed on a real machine and observed working. |
| **Expected** | Follows from the platform requirements, but not verified here. |
| **Untested** | Plausible, no evidence either way. |
| **Unsupported** | No backend exists. |

## What was actually tested

The reference path was validated on an NVIDIA CUDA host with Triton installed
and a fused MLP compile observed as `verified`. Model, VRAM, compute
capability, driver and exact library versions are intentionally not published:
they are properties of the validation host, not of FABLE. Use the runtime probe
below to read the values of the machine you are deploying on.

This is one data point, not a compatibility claim. Other NVIDIA GPUs are
**expected** to work when the toolchain below is satisfied; they are not
pre-verified by this repository.

## Requirements

| Component | Requirement | Notes |
| --- | --- | --- |
| Driver | Must support the CUDA build shipped inside `torch` | The runtime is the one bundled with PyTorch, not the system toolkit. |
| PyTorch | CUDA build (`torch.version.cuda` is not `None`) | A CPU-only torch wheel reports no CUDA devices. |
| Triton | `triton` (Linux) or `triton-windows` (Windows) | Required for the `triton_cuda` strategy. |
| `nvidia-smi` or `pynvml` | Optional | Used only to report the driver version; its absence leaves the field unknown. |

FABLE will run without a GPU or without Triton. It then reports a reduced
capability set and uses the strategies described in
[BACKEND_MATRIX.md](BACKEND_MATRIX.md) — it does not pretend Triton is
available.

## Step 1 — confirm the driver sees the GPU

```bash
nvidia-smi
```

Check the reported driver version and that the device is listed. If this fails,
FABLE cannot detect the GPU either; fix the driver before continuing.

## Step 2 — install a CUDA build of PyTorch

Use the selector at <https://pytorch.org/get-started/locally/> so the CUDA
build matches your driver. For CUDA 12.8 wheels:

```bash
pip install torch --index-url https://download.pytorch.org/whl/cu128
```

Verify:

```bash
python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available(), torch.cuda.device_count())"
```

`True` and a device count above zero are the only values FABLE treats as
evidence of an available CUDA device.

## Step 3 — install Triton

Linux:

```bash
pip install triton
```

Windows (no official upstream wheel for every version):

```bash
pip install triton-windows
```

Triton being installed is not the same as Triton working on this GPU. FABLE
reports `installed_untested` until a kernel actually compiles on the device,
then `verified`. On non-NVIDIA accelerators Triton reports `unavailable`,
because no backend for those vendors is implemented.

## Step 4 — start FABLE and read the probe result

```bash
python server.py
```

Then open the dashboard's **Hardware & Environment** page, or query the API:

```bash
curl http://127.0.0.1:8000/api/v1/system/hardware
curl http://127.0.0.1:8000/api/v1/system/devices
curl http://127.0.0.1:8000/api/v1/system/plan?m=128\&k=1024\&h=2048\&n=1024\&dtype=float16
```

What to look for:

* `devices[].name`, `vendor`, `compute_capability`, `total_memory_bytes` —
  populated from the device, not from source code.
* `devices[].supported_precisions` — each entry was probed by running a real
  tiny matrix multiply in that precision.
* `devices[].triton_status` — `verified` only after a compile is observed.
* `capabilities.backends.triton_cuda.status` — the capability the planner uses.
* `selection.selected_device` — what FABLE will execute on.

If `free_memory_bytes` is `null`, FABLE reports an unknown value and adds a
warning to the execution plan rather than assuming capacity.

## Step 5 — verify the fused path end to end

Open **Compiler Studio**, select the device, analyze a template, then optimize.
The execution plan panel must show mode `triton_cuda`, and the benchmark panel
must show a `backend: "triton"` measurement with the first call (which includes
compilation) and steady-state statistics reported separately. `compile_time_ms`
is retained as an alias of that first call, not a compile-only measurement. If
the plan shows `pytorch_cuda` or `unsupported`, read its structured error instead
of assuming the fused kernel ran.

CLI equivalents:

```bash
python -m fable.cli info
python -m fable.cli benchmark --kernel fused_mlp \
  --M 128 --K 1024 --H 2048 --N 1024 --dtype float16
```

## Multiple GPUs

All probed devices appear in `system/devices`. Select one explicitly, using an
index that the probe returned on your host (`cuda:<index>`):

```bash
curl -X POST http://127.0.0.1:8000/api/v1/system/device/select \
  -H "Content-Type: application/json" \
  -d '{"device": "cuda:<index>"}'
```

`auto` picks the CUDA device with the most free memory at selection time.
Requesting an index that was not probed returns a structured `invalid_device`
error — FABLE does not silently substitute.

## Precision notes

| dtype | NVIDIA behaviour | FABLE handling |
| --- | --- | --- |
| `float32` | Always available on CUDA | Used for the reference comparison. |
| `float16` | Supported on all probed CUDA devices | Probed, then compared with fp32 using dtype tolerances. |
| `bfloat16` | Depends on compute capability | Probe result decides; unsupported precision yields a structured error or an explicit fp32 fallback recorded in the plan. |

Tolerances are in `fable/config.py` (`float32` 1e-4, `float16` 2e-2,
`bfloat16` 3e-2). A fused result outside tolerance is reported as a failed
correctness check, never as a success.

## Containerized NVIDIA

See [CONTAINER.md](CONTAINER.md) for the image recipe, `--gpus` usage and the
`FABLE_DEPLOYMENT=container` label.

## Not supported

* AMD ROCm, Intel XPU and Apple Metal execution — no backend is implemented.
  If such a runtime is present, FABLE reports the device class and marks the
  Triton backend unavailable instead of attempting an untested path.
* CUDA toolkit versions older than the build inside the installed PyTorch wheel
  are out of scope; the wheel determines the runtime.
