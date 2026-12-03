# FABLE 3.0.0 — Services & Complete Usage Guide

**FABLE (Fast Autonomous Block-Level Execution)** is a measurement-gated PyTorch-to-Triton kernel analysis, fusion, autotuning, benchmarking, and explanation toolkit. Every measurement comes strictly from the machine executing the request; unsupported operations and missing hardware capabilities are reported explicitly rather than guessed.

> **Core Rule:** FABLE is an engineering investigation and measurement toolkit, **not** a drop-in guaranteed speedup over PyTorch. Across the 9 eligible stored `optimize` runs on an NVIDIA GeForce RTX 2050, fused Triton kernels achieved ratios from **0.120x to 0.991x** (median **0.925x**) — and FABLE records and explains those losses alongside parity runs.

---

## 1. Architecture & Services Overview

FABLE exposes **one core engine** (`fable/engine.py`) through **three thin interfaces** — the **CLI** (`fable/cli.py`), **Python SDK** (`fable/sdk.py`), and **FastAPI REST Server + React 18 Dashboard** (`fable/api/`, `frontend/`). All three read and write the same SQLite store (`data/fable.db`).

### Core Backend Services

| Service / Module | Package Path | What It Does |
| --- | --- | --- |
| **1. Hardware Intelligence Service** | `fable/hardware/` (`detector.py`, `compatibility.py`, `selector.py`) | Probes CPU, RAM, OS, Python, PyTorch, CUDA/HIP build, Triton status (`unavailable` / `installed_untested` / `verified`), GPU compute capability, SMs, and free VRAM at runtime. Never hardcodes GPU models. |
| **2. Model Capture & Pattern Matcher** | `fable/capture/`, `fable/ir/`, `fable/compiler/patterns.py` | Traces `torch.nn.Module` via `torch.fx` + `ShapeProp` (or Python source AST). Detects 8 lowered fusion patterns (`linear_gelu_linear`, `linear_relu_linear`, `swiglu`, `geglu`, `gated_elementwise`, `matmul_gelu`, `softmax`, `layernorm`) plus 2 analysed-only patterns (attention, KV-cache). Refuses unsupported graphs cleanly. |
| **3. Execution Planner & Memory/Roofline Analyzer** | `fable/analysis/` (`memory.py`, `occupancy.py`, `roofline.py`), `fable/compiler/fusion.py` | Estimates intermediate global-memory traffic saved, shared-memory requirements, and theoretical roofline/occupancy. Routes requests into 1 of 5 explicit modes: `triton_cuda`, `pytorch_cuda`, `cpu_reference`, `analysis_only`, or `unsupported`. |
| **4. Triton Compiler, Autotuner & Fingerprinted Cache** | `fable/compiler/`, `fable/kernels/`, `fable/optimizer/` | Emits parameterised Triton kernels, prunes tile configurations (`BLOCK_M`, `BLOCK_N`, `BLOCK_K`, warps, stages) against the probed shared-memory budget, runs grid/heuristic/GRPO search, and caches best configs keyed by hardware fingerprint. |
| **5. Correctness Gate & Benchmark Harness** | `fable/correctness/`, `fable/benchmark/` | Enforces `torch.allclose` numerical verification (`rtol=1e-4` for float32, `2e-2` for float16) **before** reporting any speedup. Separates compile time, first-call latency, and steady-state latency using CUDA events / `perf_counter`. |
| **6. Explanation Engine ("Why It Won or Lost")** | `fable/explanation/` | Classifies each experiment (win / parity / regression), groups causal factors (`verified`, `inferred`, `suspected`, `unknown`), lists counter-tests not yet executed, and flags data-quality issues. |
| **7. Research Intelligence, Prediction Lab & Impact Explorer** | `fable/research/`, `fable/prediction/`, `fable/impact/` | Provides Experiment Atlas filtering, Failure Library categorization, pre-run prediction registration/evaluation, and Amdahl/capacity/deployment impact modeling (distinguishing `calculated` vs `projected` metrics). |
| **8. Reproducibility & Portable Archive Service** | `fable/repro/`, `fable/store.py`, `fable/doctor.py` | Exports experiments into checksummed `.zip` archives with reproducibility manifests, validates imports without overwriting local records, compares environments, and re-runs stored experiments (`fable reproduce`). |
| **9. Terminal Chat & Local Inference Integration** | `fable/api/routes/chat.py`, `fable/inference/` | Rule-based catalogue assistant (can be disabled without changing any benchmark number) and optional Qwen2.5-0.5B / vLLM adapter page. |

---

## 2. Web Dashboard Pages (20 Routes across 5 Groups)

Start the server (`python -m fable.cli serve --host 127.0.0.1 --port 8000`) and open `http://127.0.0.1:8000`:

| Navigation Group | Page | Route | What You Can Do There |
| --- | --- | --- | --- |
| **Observe** | **Command Center** | `/` | View execution mode badge (`cuda` or `cpu`), store summary, recent runs, baseline-suspect exclusions, and implemented capabilities. |
| | **Hardware & Environment** | `/hardware` | Inspect probed CPU/GPU/software stack, precision matrix, backend capabilities, and select active device (`auto` or `cuda:i`). |
| | **Runtime Monitor** | `/monitor` | Watch live backend CPU, memory, and GPU telemetry. |
| | **Optimization History** | `/history` | Browse all persisted runs in `data/fable.db` with device, strategy, and verification status. |
| **Build** | **Compiler Studio** | `/compiler` | Pick a built-in template (`gelu_mlp`, `swiglu_mlp`, etc.) or paste Python code; run `Analyze` (FX capture + fusion plan) or `Optimize` (compile + verify + benchmark). |
| | **Fusion Explorer** | `/fusion` | Inspect the FABLE IR operator sequence, detected fusable blocks, and unsupported operators. |
| | **Kernel Lab** | `/lab` | Execute, numerically verify, and benchmark individual Triton kernels (`fused_mlp`, `matmul_gelu`, `layernorm`, `softmax`, `gated_elementwise`). Requires CUDA. |
| | **Autotuning Center** | `/autotune` | Run and compare tuning strategies over tile dimensions; inspect device-fingerprinted cache entries. |
| **Measure** | **Benchmark Center** | `/benchmarks` | Compare compile time, first-call latency, steady-state latency, and environment metadata side-by-side. |
| | **M/K/N Profiler** | `/profiler` | Sweep batch/sequence (`M`) and hidden (`K`, `N`) dimensions to see where fusion helps or regresses. |
| | **Memory & Roofline** | `/memory` | View analytical memory traffic savings and roofline arithmetic-intensity estimates. |
| **Analyze** | **Terminal Chatbot** | `/chat` | Ask questions about supported patterns, kernel templates, and stored diagnostics. |
| | **Model Runtime** | `/inference` | Optional Qwen2.5-0.5B local inference integration controls (requires `.[ui]`). |
| **Research** | **Why It Won or Lost** | `/why` | Deep-dive verdict for any experiment (e.g. `/why?experiment=12`) with causal evidence tiers and missing counter-tests. |
| | **Experiment Atlas** | `/atlas` | Filter all experiments by status, shape, strategy, and baseline-suspect flags. |
| | **Failure Library** | `/failures` | Inspect categorized failure modes, declined plans, and evidence gaps across stored runs. |
| | **Prediction Lab** | `/predictions` | Register pre-run performance predictions and evaluate prediction accuracy honestly (withheld when sample size is 0/small). |
| | **Impact Explorer** | `/impact` | Simulate system-level impact using Amdahl's Law, capacity, and deployment models (explicitly refuses flagged baselines). |
| **Utility** | **Settings** / **About & Limits** | `/settings`, `/about` | View server config, compatibility matrix, and documented scope boundaries. |

---

## 3. REST API Services (`/api/v1/*` and `/api/*`)

Interactive Swagger OpenAPI docs are served at `http://127.0.0.1:8000/api/docs`.

### Primary Hardware-Aware v1 Endpoints (`/api/v1`)
* `GET /api/v1/system/hardware` — Full runtime hardware snapshot (`?refresh=true`, `?requested=cuda:0`).
* `GET /api/v1/system/environment` — OS, Python, PyTorch, CUDA, Triton, and deployment details.
* `GET /api/v1/system/capabilities` — Supported backends, precision matrix, kernel readiness.
* `GET /api/v1/system/devices` & `POST /api/v1/system/device/select` — List devices or override active device.
* `GET /api/v1/system/plan` — Preview workload feasibility for given `M, K, H, N` and `dtype`.
* `POST /api/v1/compiler/analyze` — Capture and analyze a built-in template or custom Python module.
* `POST /api/v1/compiler/optimize` — Run the full pipeline (foreground or async job).
* `GET /api/v1/compiler/jobs/{job_id}` — Poll async optimization job progress and result.
* `GET /api/v1/benchmark/{benchmark_id}` — Retrieve a persisted benchmark record with environment snapshot.

### Research, Impact & Lab Endpoints (`/api`)
* `GET /api/health` — Service health & database check.
* `GET /api/templates`, `GET /api/patterns`, `GET /api/kernels` — Catalogs of built-in workloads, patterns, and kernels.
* `POST /api/analyze`, `POST /api/memory`, `GET /api/roofline` — Graph capture & analytical memory/roofline estimation.
* `POST /api/execute`, `POST /api/verify`, `POST /api/benchmark`, `POST /api/autotune`, `POST /api/profiler` — Kernel Lab execution & sweeps (CUDA required).
* `GET /api/research/overview`, `GET /api/research/atlas`, `GET /api/research/experiments/{id}`, `GET /api/research/failures`, `GET /api/research/predictions` — Research intelligence views.
* `GET /api/impact/candidates`, `POST /api/impact/simulate`, `POST /api/impact/report` — Impact Explorer simulation & report builder.

---

## 4. How to Use FABLE (Step-by-Step)

### Step 1 — Activate Environment & Run Diagnostics (`doctor`)
From `D:\02_Coding_and_Projects\AI_and_Machine_Learning\Projects_Collection\fable`:

```powershell
.venv\Scripts\activate
python -m fable.cli doctor
python -m fable.cli info
```

* **`cuda_execution` mode:** CUDA GPU + Triton verified — full compile, autotune, verify, and benchmark pipeline runs live.
* **`history_only` mode (CPU laptop/desktop):** Graph capture, pattern analysis, compile planning, explanation, atlas/impact analysis, and archive export/import all work normally; GPU kernel execution declines cleanly with an explicit reason instead of faking numbers.

### Step 2 — Explore Templates & Analyze a Model (Works on CPU & GPU)

```powershell
python -m fable.cli templates
python -m fable.cli analyze --template gelu_mlp --seq 512
python -m fable.cli analyze --template attention_block --seq 128
```

* `gelu_mlp` (`Linear -> GELU -> Linear`) is detected as `linear_gelu_linear` and marked fusable (`fused_mlp`).
* `attention_block` demonstrates conservative refusal/partial detection: attention ops are reported as analysed-not-lowered rather than silently replaced.

Built-in templates (`TEMPLATES` in `fable/capture/templates.py`):
`gelu_mlp`, `relu_mlp`, `swiglu_mlp`, `geglu_mlp`, `normed_residual`, `attention_block`, `matmul_gelu`.

### Step 3 — Optimize, Verify & Benchmark (CUDA + Triton)

```powershell
python -m fable.cli optimize --template gelu_mlp --seq 512 --strategy grid --report outputs\run_report.json
python -m fable.cli benchmark --kernel fused_mlp --M 512 --K 1024 --H 2048 --N 1024 --dtype float32
python -m fable.cli verify --kernel fused_mlp --M 512 --K 1024 --H 2048 --N 1024
python -m fable.cli profile --kernel matmul_gelu --device auto
```

### Step 4 — Inspect Explanations, Generate Reports & Share Reproducible Archives

```powershell
python -m fable.cli explain 12
python -m fable.cli predict list
python -m fable.cli report --format markdown
python -m fable.cli export fable-archive.zip
python -m fable.cli import fable-archive.zip --dry-run
python -m fable.cli reproduce 12 --compare-only
```

### Step 5 — Use the Python SDK in Your Own PyTorch Code

```python
import torch
import fable
from fable.hardware import hardware_snapshot

print(hardware_snapshot().as_dict())

model = torch.nn.Sequential(
    torch.nn.Linear(1024, 2048),
    torch.nn.GELU(),
    torch.nn.Linear(2048, 1024),
)
x = torch.randn(8, 512, 1024)

# Static capture & fusion plan (works on CPU or CUDA)
analysis = fable.analyze(model, example_inputs=(x,))
print(analysis.as_dict()["summary"])

# Full compile + verify + benchmark (requires CUDA + Triton)
optimized = fable.optimize(model, example_inputs=(x,))
print("Decision:", optimized.plan.decision)
print("Executable:", optimized.executable, "Verified:", optimized.verified)
if optimized.executable:
    y = optimized(x)
    print(optimized.benchmark())
```

### Step 6 — Launch the Web Dashboard & API Server

```powershell
python -m fable.cli serve --host 127.0.0.1 --port 8000
```

* Dashboard UI: `http://127.0.0.1:8000`
* Swagger API Docs: `http://127.0.0.1:8000/api/docs`
* Health Check: `http://127.0.0.1:8000/api/health`
