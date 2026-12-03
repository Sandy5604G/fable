# FABLE 3.0.0 — Video Demo & User Walkthrough Recording Script

**Project:** FABLE — Fast Autonomous Block-Level Execution  
**Target Duration:** 6 – 8 Minutes (1080p)  
**Purpose:** Clearly explain **what services FABLE provides**, **how to install and check it**, and **how to use the CLI, Python SDK, FastAPI REST API, and 20-page React Dashboard** — both on a CUDA+Triton machine and in CPU `history_only` mode.

---

## 1. Pre-Recording Checklist (Do Before Pressing Record)

### Step 1 — Start the FABLE Server (Backend API + Built React Dashboard)
Open Terminal 1 in `D:\02_Coding_and_Projects\AI_and_Machine_Learning\Projects_Collection\fable`:

```powershell
.venv\Scripts\activate
python -m fable.cli serve --host 127.0.0.1 --port 8000
```

### Step 2 — Keep a Second Terminal Ready for Live CLI Demos
Open Terminal 2 in the same folder with `.venv` activated:

```powershell
.venv\Scripts\activate
python -m fable.cli doctor
```

### Step 3 — Open Browser Tabs in Exact Order

| Tab | Page | URL |
| --- | --- | --- |
| 1 | **Command Center (Overview)** | `http://127.0.0.1:8000/` |
| 2 | **Hardware & Environment** | `http://127.0.0.1:8000/hardware` |
| 3 | **Compiler Studio** | `http://127.0.0.1:8000/compiler` |
| 4 | **Kernel Lab & Autotuning** | `http://127.0.0.1:8000/lab` |
| 5 | **Why It Won or Lost (Exp #12)** | `http://127.0.0.1:8000/why?experiment=12` |
| 6 | **Experiment Atlas** | `http://127.0.0.1:8000/atlas` |
| 7 | **Failure Library & Prediction Lab** | `http://127.0.0.1:8000/failures` |
| 8 | **Impact Explorer** | `http://127.0.0.1:8000/impact` |
| 9 | **Swagger REST API Docs** | `http://127.0.0.1:8000/api/docs` |

### Step 4 — Start Screen Recording on Windows
Run the included PowerShell recorder (or press `Win + Alt + R` / OBS):

```powershell
.\scripts\start_screen_record.ps1
```

---

## 2. Scene Timeline

| Scene | Time | Screen | What You Show & Explain |
| --- | --- | --- | --- |
| **1** | 0:00 – 0:50 | Tab 1 (Command Center) + Architecture | What FABLE is, its governing rule (*report what is true on this machine*), and all services provided |
| **2** | 0:50 – 1:50 | Terminal 2 (`doctor`, `info`, `templates`) | First-time setup, `cuda_execution` vs `history_only` mode, built-in templates |
| **3** | 1:50 – 3:00 | Terminal 2 (`analyze`) + Tab 3 (Compiler Studio) + Tab 2 (Hardware) | Runtime hardware probing, FX graph capture, pattern matching (`gelu_mlp` vs `attention_block`), explicit fusion plan |
| **4** | 3:00 – 4:10 | Tab 4 (Kernel Lab) + Autotuning + Benchmarks | How Triton kernels, autotune pruning, numerical `allclose` gate, and compile/first-call/steady-state timing work |
| **5** | 4:10 – 5:30 | Tab 5 (`/why?experiment=12`) + Tab 6 (`/atlas`) + Tab 7 (`/failures`) | Signature research services: Why It Won or Lost, Experiment Atlas, Failure Library, honest 0.120x–0.991x results & excluded baselines |
| **6** | 5:30 – 6:30 | Tab 8 (Impact Explorer) + Terminal (`export` / `reproduce`) | Impact modeling (`calculated` vs `projected`), portable checksummed archives, cross-machine reproducibility |
| **7** | 6:30 – 7:20 | Tab 9 (Swagger `/api/docs`) + `fable/sdk.py` | REST API (`/api/v1/*`) & Python SDK (`fable.analyze`, `fable.optimize`), summary & close |

---

## 3. Scene-by-Scene Teleprompter Script

### Scene 1 — Introduction & FABLE Services Overview (0:00 – 0:50)
**On Screen:** Tab 1 (`http://127.0.0.1:8000/` — Command Center)

> *"Hi everyone — today I'm walking you through **FABLE** (Fast Autonomous Block-Level Execution), version 3.0.0, and showing every service it provides and how to use it end-to-end.*
>
> *FABLE is a measurement-gated toolkit for analyzing PyTorch transformer MLPs, detecting fusable operator blocks, generating and autotuning Triton GPU kernels, verifying numerical correctness, and explaining why a kernel actually won or lost on the real hardware running the request.*
>
> *Its governing rule is simple: **report what is true on this machine**. If a kernel is slower than PyTorch, FABLE stores and explains the regression instead of hiding it. If this machine has no CUDA GPU, FABLE still runs analysis, research intelligence, and reproducibility checks honestly without inventing GPU numbers."*

---

### Scene 2 — Diagnostics & CLI Usage (`doctor`, `info`, `templates`) (0:50 – 1:50)
**On Screen:** Terminal 2

```powershell
python -m fable.cli doctor
python -m fable.cli info
python -m fable.cli templates
```

> *"The first command every user should run is `python -m fable.cli doctor`. This runs our Hardware Intelligence & Installation Diagnostic service.*
>
> *Notice it reports an explicit execution mode: `cuda_execution` when an NVIDIA GPU with verified Triton is present, or `history_only` on a CPU-only laptop. CPU history mode is a first-class workflow — not an error.*
>
> *Next, `fable info` probes the CPU, RAM, PyTorch build, and CUDA/Triton versions live at runtime — no GPU names or memory limits are ever hardcoded. And `fable templates` lists the 7 built-in PyTorch reference workloads: `gelu_mlp`, `relu_mlp`, `swiglu_mlp`, `geglu_mlp`, `normed_residual`, `attention_block`, and `matmul_gelu`."*

---

### Scene 3 — Model Capture, Pattern Detection & Hardware Probing (1:50 – 3:00)
**On Screen:** Terminal 2 -> Tab 2 (`/hardware`) -> Tab 3 (`/compiler`)

```powershell
python -m fable.cli analyze --template gelu_mlp --seq 512
python -m fable.cli analyze --template attention_block --seq 128
```

> *"Now let's use the Capture and Pattern Matching service. Running `fable analyze` on `gelu_mlp` traces the `torch.nn.Module` using `torch.fx` and `ShapeProp`, identifies the `Linear -> GELU -> Linear` pattern, calculates intermediate memory traffic saved, and builds a compile plan.*
>
> *By contrast, running `analyze` on `attention_block` shows FABLE's conservative safety guard: attention is matched in the catalogue as analysed-but-not-lowered, so FABLE refuses to lower it into a generic fallback kernel.*
>
> *In the web dashboard, **Hardware & Environment** (`/hardware`) exposes all probed device attributes and lets you switch between `auto` and explicit `cuda:i` devices, while **Compiler Studio** (`/compiler`) lets you pick any template or paste Python source to run Analysis or Optimization directly from the browser."*

---

### Scene 4 — Kernel Lab, Autotuning & Measurement Gate (3:00 – 4:10)
**On Screen:** Tab 4 (`/lab`) -> `/autotune` -> `/benchmarks`

> *"Next are the Build and Measure services in the sidebar:*
> *1. **Kernel Lab** (`/lab`) and **Autotuning Center** (`/autotune`) let you run individual Triton kernels (`fused_mlp`, `matmul_gelu`, `layernorm`, `softmax`, `gated_elementwise`), prune tile configurations against the GPU's probed shared-memory budget, and store best configurations in a device-fingerprinted cache.*
> *2. **Benchmark Center** (`/benchmarks`), **M/K/N Profiler** (`/profiler`), and **Memory & Roofline** (`/memory`) enforce FABLE's measurement gate: every candidate must pass `torch.allclose` numerical verification before any timing is accepted, and compile time, first-call latency, and steady-state latency are always reported separately."*

*(If recording on a CPU-only laptop, note plainly: "Because this host has no CUDA GPU, Kernel Lab cleanly declines live Triton execution instead of faking numbers — and we can inspect all stored RTX 2050 experimental runs right in the Research tabs.")*

---

### Scene 5 — Research Intelligence: Why It Won or Lost, Atlas & Failure Library (4:10 – 5:30)
**On Screen:** Tab 5 (`/why?experiment=12`) -> Tab 6 (`/atlas`) -> Tab 7 (`/failures`)

> *"This brings us to FABLE's signature Research services.*
> *In **Experiment Atlas** (`/atlas`), you see all 14 stored records from our NVIDIA RTX 2050 runs. Notice the transparency: 3 anomalous records (`#7`, `#8`, `#11`) had 11.8x inflated baselines and are automatically flagged and excluded from aggregates. Across the 9 eligible optimize runs, ratios range from `0.120x` to `0.991x` with a median of `0.925x`.*
>
> *Clicking Experiment 12 opens **Why It Won or Lost** (`/why?experiment=12`). Instead of guessing, the Explanation Engine labels every causal factor as `verified`, `inferred`, `suspected`, or `unknown`, lists which counter-tests were not run, and calls `0.991x` **parity**, not a speedup.*
>
> *In **Failure Library** (`/failures`) and **Prediction Lab** (`/predictions`), users can inspect failure categories, register pre-run predictions, and see accuracy withheld honestly whenever sample counts are insufficient."*

---

### Scene 6 — Impact Explorer & Cross-Machine Reproducibility (5:30 – 6:30)
**On Screen:** Tab 8 (`/impact`) -> Terminal 2 (`explain`, `export`, `reproduce`)

```powershell
python -m fable.cli explain 12
python -m fable.cli export outputs\fable-demo-archive.zip --overwrite
python -m fable.cli reproduce 12 --compare-only
```

> *"In **Impact Explorer** (`/impact`), engineers can model deployment capacity and Amdahl speedups from real experiments — and the service explicitly refuses baseline-suspect records like Experiment 11 and labels regressions honestly.*
>
> *Finally, the **Reproducibility Service** lets you export experiments with `fable export` into a SHA-256 checksummed zip archive containing a full reproducibility manifest, import it on another machine without overwriting local records, and run `fable reproduce` to compare hardware environments and re-verify results."*

---

### Scene 7 — REST API (`/api/v1`) & Python SDK (6:30 – 7:20)
**On Screen:** Tab 9 (`http://127.0.0.1:8000/api/docs`) + `fable/sdk.py` in editor

> *"Everything we just used in the CLI and Dashboard is also available programmatically:*
> *— Over HTTP via the **FastAPI REST API** documented at `/api/docs`, with hardware-aware `/api/v1/system/*`, `/api/v1/compiler/*`, `/api/research/*`, and `/api/impact/*` endpoints.*
> *— And directly in Python via the **SDK**: `fable.analyze(model, example_inputs=(x,))` and `fable.optimize(model, example_inputs=(x,))`.*
>
> *All three interfaces call the exact same engine and produce the exact same verifiable SQLite record. Check `docs/SERVICES_AND_USAGE_GUIDE.md` for the complete reference. Thanks for watching!"*
