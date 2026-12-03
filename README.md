# FABLE — Fast Autonomous Block-Level Execution

FABLE is a kernel analysis, fusion, autotuning and benchmarking toolkit for
PyTorch transformer MLPs, with a hardware-aware control plane and a web
dashboard. It captures a model with PyTorch FX, decides which blocks can be
fused, generates and autotunes Triton kernels, verifies the result numerically,
and measures it on the machine that actually runs the request.

The project has one governing rule: **report what is true on this machine**.

**FABLE does not currently establish a general performance advantage over
PyTorch.** It reports measured results either way, including losses and null
findings; see [docs/RESEARCHER_GUIDE.md](docs/RESEARCHER_GUIDE.md).

* Hardware is probed at runtime. No GPU model, memory size, architecture, CUDA
  version, driver version, core count or device count is hardcoded.
* Unknown values stay `null` (shown as `—`), never a plausible default.
* No silent fallback. When a strategy is unavailable, the response carries a
  structured error naming the reason and the fallback that was chosen.
* An optimization is reported as successful only after the fused kernel
  executed and passed numerical verification.
* Compile time, first-call latency and steady-state latency are reported
  separately. CPU and GPU measurements are never mixed.
* The dashboard describes the backend execution machine. The browser's GPU is
  never queried or displayed.
* AMD/ROCm, Intel XPU and Apple Metal execution are not supported; no backend
  is implemented for them and none is claimed.

---

## Table of contents

1. [Architecture](#architecture)
2. [Quick start](#quick-start)
3. [Live deployments & cloud hosting](#live-deployments--cloud-hosting)
4. [Dashboard](#dashboard)
5. [Hardware intelligence and execution plans](#hardware-intelligence-and-execution-plans)
6. [Endpoints](#endpoints)
7. [CLI and SDK](#cli-and-sdk)
8. [Tests](#tests)
9. [Documentation](#documentation)
10. [Compatibility status](#compatibility-status)
11. [License](#license)

---

## Architecture

```text
frontend/                 React 18 + Vite + Tailwind dashboard
fable/
  hardware/               Hardware Intelligence Service
    detector.py           runtime probes: devices, CPU, software, deployment
    compatibility.py      capability discovery + execution planning
    selector.py           auto / explicit / override device selection
    models.py             normalized snapshot, plan and issue schemas
  capture/                PyTorch FX capture, symbolic trace, shape propagation
  analysis/               AST analysis, graph analysis, roofline, memory
  ir/                     FABLE IR and fusion candidates
  compiler/               codegen, Triton kernel source, export
  kernels/                Triton kernels + PyTorch reference implementations
  optimizer/              autotune strategies and the device-fingerprinted cache
  correctness/            tolerance-based numerical comparison
  benchmark/              CUDA-event / perf_counter harness, environment snapshot
  engine.py               plan → compile → autotune → verify → benchmark
  api/                    FastAPI app, routes (legacy + /api/v1), schemas
  sdk.py                  Python SDK
  cli.py                  command line interface
server.py                 API + dashboard server entry point
docs/                     installation, compatibility, deployment, methodology
tests/                    hardware scenarios, cache validity, real-GPU suite
```

The pipeline records, for every step, which device and backend produced the
result. Stages that cannot run on this machine are skipped with a stated reason,
not simulated.

---

## Quick start

```bash
# Python environment (see docs/INSTALL.md for details)
python -m venv .venv
. .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -e .                # core: analysis, history, doctor, export/import
pip install torch --index-url https://download.pytorch.org/whl/cu128   # or /cpu
pip install -e ".[gpu]"         # Triton; Windows: pip install triton-windows
# pip install -e ".[ui]"        # transformers, for the inference page
# pip install -e ".[all]"       # everything

# Dashboard assets
cd frontend && npm install && npm run build && cd ..

# Run
python server.py                # http://127.0.0.1:8000
```

Check the installation before optimizing anything:

```bash
python -m fable.cli doctor
```

If the dashboard was not built, `/` returns a JSON message with the build
command and the API stays usable.

Check what the machine can do before optimizing anything:

```bash
python -m fable.cli doctor                    # installation and execution mode
python -m fable.cli info                      # hardware and environment report
curl http://127.0.0.1:8000/api/v1/system/hardware
curl http://127.0.0.1:8000/api/v1/system/capabilities
```

---

## Live deployments & cloud hosting

Because no cloud host currently offers a permanent 24/7 NVIDIA GPU completely free without a payment card on file, this repository pairs an always-on CPU deployment with an on-demand cloud GPU notebook:

| Target | Link | Mode | Notes |
| --- | --- | --- | --- |
| **Render Free (24/7 Always-On)** | `https://fable-dhze.onrender.com` | `cpu_reference` | Built via `Dockerfile.render` + `render.yaml`; works 24/7 with zero credit card (sleeps after 15 min idle, ~1 min cold wake). Dashboard, FX/AST capture, memory/traffic analysis, history, predictions, research, and impact explorer work; CUDA/Triton report unavailable. |
| **Google Colab + ngrok (Cloud GPU)** | [Open Colab Notebook](https://colab.research.google.com/drive/1p-rQEOWe78RqD5ayN9__qYi6sQ2nExUo) | `triton_cuda` (`Tesla T4`) | Runs live CUDA + Triton on Google Colab's free T4 GPU and exposes a public HTTPS link via ngrok while the Colab session is running. |
| **Modal (`modal_app.py`)** | Self-deployed (`modal deploy modal_app.py`) | `triton_cuda` (`T4` / `L4` / `A10G`) | `$0/mo` Starter plan (`$30/mo` free credits, scale-to-zero auto-wake); requires a payment method on file. |
| **CUDA Docker (`Dockerfile`)** | Self-hosted / RunPod | `triton_cuda` | Production CUDA image for any NVIDIA GPU host. |

See [docs/DEPLOY_CLOUD.md](docs/DEPLOY_CLOUD.md) for step-by-step instructions for Render, Colab + ngrok, Modal, Hugging Face Spaces (PRO), and CUDA Docker.

---

## Dashboard

| Page | Purpose |
| --- | --- |
| Overview | Environment summary, capability badges, selected device, quick actions |
| Hardware & Environment | Full probe: devices, precision matrix, backends, memory, workload preview, diagnostics |
| Compiler Studio | Analyze → execution plan → optimize → correctness → measured results |
| Kernel Lab | Run, verify and benchmark a single kernel on the selected device |
| Autotuning | Compare search strategies; results carry the device fingerprint |
| Profiler | M/K/N sweeps with per-shape backend metadata |
| Benchmarks | Compile / first-call / steady-state separation, environment metadata |
| Memory | Analytical memory and roofline estimates, clearly labelled as estimates |
| Inference | Qwen2.5-0.5B integration path |
| History | Persisted experiments with execution mode, device and strategy |
| Runtime Monitor | Live backend GPU/CPU/memory metrics |
| Settings / About | Configuration and capability matrix |

Every hardware-dependent page reads `/api/v1/system/*`. Device selection is
process-wide and can be changed in the Hardware page; `auto` picks the CUDA
device with the most free memory, and an explicit `cuda:<i>` in a request always
wins.

---

## Hardware intelligence and execution plans

`GET /api/v1/system/hardware` returns a normalized snapshot
(`schema: fable.hardware/1`) containing:

* devices: id, name, vendor, compute capability, total/free memory, precision
  probe results, Triton status (`unavailable` / `installed_untested` /
  `verified`), notes
* CPU: model, architecture, physical/logical cores, total/available memory,
  probed precisions
* software: OS, Python, torch, CUDA/HIP build, Triton, driver, device count
* deployment: mode and `execution_host: backend`
* selection: requested device, selected device, reason
* capabilities: backend status, precision matrix, kernel status, integrations
* issues: structured diagnostics

Execution planning turns that into one of these strategies:

| Mode | Backend | When |
| --- | --- | --- |
| `triton_cuda` | Triton | CUDA device selected, Triton installed, vendor validated |
| `pytorch_cuda` | PyTorch | CUDA device selected, fused path unavailable |
| `cpu_reference` | PyTorch | CPU selected, or an explicit fallback |
| `analysis_only` | PyTorch | Static analysis and capture, no execution |
| `unsupported` | — | No feasible strategy; nothing runs |

Unfeasible requests return structured errors (`invalid_device`,
`unsupported_precision`, `insufficient_memory`, `triton_unavailable`,
`triton_backend_untested`) with the fallback that was actually chosen. See
[docs/BACKEND_MATRIX.md](docs/BACKEND_MATRIX.md).

Memory feasibility uses live free memory and a safety fraction
(`FABLE_MEMORY_SAFETY`, default 0.85). The workload is never reduced silently.

---

## Endpoints

All hardware-aware endpoints live under `/api/v1` and are described in the
OpenAPI docs at `/api/docs`.

| Method | Path | Purpose |
| --- | --- | --- |
| GET | `/api/v1/system/hardware` | Full hardware snapshot (`?refresh=true`, `?requested=`) |
| GET | `/api/v1/system/environment` | Software, CPU, deployment |
| GET | `/api/v1/system/capabilities` | Backends, precisions, kernels, integrations |
| GET | `/api/v1/system/devices` | Probed devices and current selection |
| POST | `/api/v1/system/device/select` | Set the process-wide device override |
| GET | `/api/v1/system/plan` | Workload feasibility preview (M/K/H/N, dtype) |
| POST | `/api/v1/compiler/analyze` | Capture and analyze a template or source |
| POST | `/api/v1/compiler/optimize` | Full pipeline, foreground or background job |
| GET | `/api/v1/compiler/jobs/{job_id}` | Job status, execution plan, measured result |
| GET | `/api/v1/benchmark/{benchmark_id}` | Persisted benchmark/experiment record |

The original `/api/*` routes remain for the lab, profiler and chat features.
Benchmark records embed an environment snapshot so results are only comparable
within the same device/backend/dtype/software stack.

---

## CLI and SDK

```bash
python -m fable.cli info                      # hardware and environment report
python -m fable.cli templates                 # built-in model templates
python -m fable.cli analyze --template gelu_mlp --seq 512
python -m fable.cli optimize --template swiglu_mlp --seq 512 --strategy grid --report report.json
python -m fable.cli benchmark --kernel fused_mlp --M 512 --K 1024 --H 2048 --N 1024 --dtype float16
python -m fable.cli verify --kernel fused_mlp --M 512 --K 1024 --H 2048 --N 1024
python -m fable.cli profile --kernel matmul_gelu --device auto
python -m fable.cli doctor                    # installation / execution mode
python -m fable.cli explain 12                # why an experiment won or lost
python -m fable.cli reproduce 12              # rebuild and re-run a stored experiment
python -m fable.cli export archive.zip        # portable archive of the history
python -m fable.cli import archive.zip --dry-run
python -m fable.cli report --format markdown  # research report from the store
python -m fable.cli serve --host 127.0.0.1 --port 8000
```

A stored experiment can be re-run on another machine: `export` writes a zip
with a per-experiment reproducibility manifest, and `reproduce` compares the
environment, rebuilds the model from its stored source, re-executes and reports
one named outcome (`reproduced`, `reproduced_with_variation`,
`correctness_mismatch`, `environment_incompatible`, `execution_unavailable`,
`insufficient_evidence`). It never claims a reproduction it did not perform.

```python
import torch
import fable
from fable.hardware import hardware_snapshot

print(hardware_snapshot().as_dict())        # what this machine is

x = torch.randn(8, 512, 1024)
model = some_mlp_module                     # any nn.Module FABLE can capture
optimized = fable.optimize(model, example_inputs=(x,))

print(optimized.plan.decision)              # fuse / decline, with reasons
print(optimized.executable, optimized.verified)
if optimized.executable:
    y = optimized(x)                        # fused Triton kernel
    print(optimized.benchmark())            # re-measured on this device
```

`fable.optimize` returns a `FableModule` whose result records the selected
device and execution mode. Calling it raises with the compiler's reasons if no
executable full-graph candidate exists; it never silently runs something else.

---

## Tests

```bash
# Runs anywhere; the unittest suite needs no GPU (pytest only for the modules below)
python -m unittest discover -s tests

# pytest-only modules
python -m pytest tests/test_hardware_scenarios.py tests/test_hardware_cache.py -q

# Requires a real CUDA device with Triton; skipped otherwise
FABLE_REAL_GPU_TESTS=1 python -m pytest tests/test_hardware_integration.py -q
```

The scenario suite mocks hardware snapshots to cover CPU-only hosts, verified
and untested NVIDIA devices, missing Triton, non-NVIDIA vendors, invalid device
requests, unsupported precision, insufficient memory, unknown free memory and
override semantics. The cache suite verifies that a device-fingerprint change
invalidates tuning results.

---

## Documentation

| Document | Contents |
| --- | --- |
| [docs/USER_GUIDE.md](docs/USER_GUIDE.md) | Install, `doctor`, daily use, export/import, common situations |
| [docs/RESEARCHER_GUIDE.md](docs/RESEARCHER_GUIDE.md) | Manifest, archive format, reproduction outcomes, evidence limits |
| [docs/DEVELOPER_GUIDE.md](docs/DEVELOPER_GUIDE.md) | Modules, store migrations, conventions, tests, release checks |
| [docs/RELEASE_NOTES_v3.md](docs/RELEASE_NOTES_v3.md) | What 3.0.0 adds, upgrade notes, verification |
| [docs/INSTALL.md](docs/INSTALL.md) | Environment, PyTorch/Triton install, frontend build, env vars, verification |
| [docs/HARDWARE_AUDIT.md](docs/HARDWARE_AUDIT.md) | Audit of every previously hardcoded assumption, with correction and test |
| [docs/HARDWARE_COMPATIBILITY.md](docs/HARDWARE_COMPATIBILITY.md) | Device classes, precision matrix, tested/expected/untested/unsupported |
| [docs/BACKEND_MATRIX.md](docs/BACKEND_MATRIX.md) | Strategy decision order and integration status |
| [docs/CPU_ONLY.md](docs/CPU_ONLY.md) | What works without a GPU and what does not |
| [docs/NVIDIA_SETUP.md](docs/NVIDIA_SETUP.md) | CUDA environment setup and verification |
| [docs/CONTAINER.md](docs/CONTAINER.md) | Docker and Kubernetes recipes |
| [docs/REMOTE_DEPLOYMENT.md](docs/REMOTE_DEPLOYMENT.md) | Remote backend, API usage, security |
| [docs/DEPLOY_CLOUD.md](docs/DEPLOY_CLOUD.md) | Free cloud hosting: Render 24/7 CPU, Google Colab T4 + ngrok, Modal, CUDA Docker |
| [docs/TROUBLESHOOTING.md](docs/TROUBLESHOOTING.md) | Error codes, diagnostics, common failures |
| [docs/BENCHMARK_METHODOLOGY.md](docs/BENCHMARK_METHODOLOGY.md) | Timing method, statistics, correctness gating, cache validity |

---

## Compatibility status

No universal compatibility is claimed.

| Environment | Status |
| --- | --- |
| Windows, NVIDIA CUDA, Triton (`triton-windows`) | **Tested** on NVIDIA CUDA hosts; exact model and versions come from the runtime probe |
| Linux, NVIDIA CUDA, Triton | **Expected** — same code path, not exercised in this repository's runs |
| CPU-only, any OS | **Tested** at the analysis/reference level; fused kernels unavailable |
| Container with GPU passthrough | **Expected** — recipe provided, not exercised here |
| AMD ROCm / Intel XPU | **Unsupported** — no backend implemented |
| Apple Metal | **Unsupported** |

Validation is performed on an NVIDIA CUDA host with Triton installed. Model,
memory, compute capability, driver and runtime versions are deliberately not
published as fixed values: every deployment differs, and FABLE reports the
machine it actually runs on. Run `GET /api/v1/system/hardware` (or
`python -m fable.cli hardware`) on your host to see the environment that was
validated against your own installation; nothing in this repository needs to be
edited for that report to be correct.

---

## License

MIT — see [LICENSE](LICENSE).
