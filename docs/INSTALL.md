# Installation

FABLE runs on any machine that can install PyTorch. A CUDA GPU is optional; it
only changes which execution strategies are available. The installer does not
choose a GPU version for you and the backend never reads a hardware model from
configuration.

## Requirements

- Python 3.10+ (the validated environment is 3.12 / 3.11)
- PyTorch matching the machine (CPU build or CUDA build)
- Node.js 18+ (only if you build the dashboard)
- Optional: NVIDIA driver and a CUDA build of PyTorch for Triton kernels
- Optional: Triton (`triton` on Linux, `triton-windows` on Windows)

## 1. Create an environment

Linux / macOS:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
```

Windows PowerShell:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
```

## 2. Install PyTorch for *this* machine

Follow the selector at <https://pytorch.org/get-started/locally/>. Two examples:

```bash
# CPU-only
pip install torch --index-url https://download.pytorch.org/whl/cpu

# CUDA 12.8 build
pip install torch --index-url https://download.pytorch.org/whl/cu128
```

Do not copy a CUDA wheel from another machine. If `torch.cuda.is_available()` is
false after installation, FABLE will report CPU execution — it will not pretend
otherwise.

## 3. Install FABLE and the backend

```bash
pip install -e .
pip install fastapi uvicorn pydantic psutil
pip install triton            # Linux
pip install triton-windows    # Windows (if you want fused kernels)
```

`requirements.txt` lists the runtime packages; install the PyTorch build first
so pip does not replace it with a CPU-only wheel.

## 4. Build the dashboard

```bash
cd frontend
npm install
npm run build
cd ..
```

The build output goes to `frontend/dist`, which the backend serves. For UI
development use `npm run dev` instead; it proxies `/api` to the backend.

## 5. Run

```bash
python server.py
# http://127.0.0.1:8000
```

## 6. Verify what was detected

```bash
curl http://127.0.0.1:8000/api/v1/system/hardware
curl http://127.0.0.1:8000/api/v1/system/capabilities
```

The first response contains the probed devices, CPU, deployment mode and
issues. The second contains the backend status that the UI displays.

## Environment variables

| Variable | Default | Purpose |
|----------|---------|---------|
| `FABLE_HOST` | `127.0.0.1` | Bind address |
| `FABLE_PORT` | `8000` | Bind port |
| `FABLE_DEVICE` | `auto` | Default selection: `auto`, `cpu`, `cuda`, `cuda:<i>` |
| `FABLE_MEMORY_SAFETY` | `0.85` | Fraction of free memory a workload may use |
| `FABLE_ALLOW_CPU_FALLBACK` | `true` | Permit CPU reference fallback |
| `FABLE_DEPLOYMENT` | auto | Override deployment detection (`local`, `container`, `remote`, `server`) |
| `FABLE_MAX_M/K/N` | `8192` | API safety limits for workload dimensions |
| `FABLE_CACHE_DIR` | `./cache` | Autotune cache location |
| `FABLE_DATA_DIR` | `./data` | SQLite experiment store |
| `FABLE_QWEN_MODEL` | `Qwen/Qwen2.5-0.5B-Instruct` | Model Runtime identifier |
| `FABLE_ALLOW_DOWNLOAD` | `true` | Allow model downloads |

## Tests

```bash
python -m pytest tests/test_hardware_scenarios.py tests/test_hardware_cache.py -q
```

These tests mock every probe and pass on a CPU-only machine. Real-device
checks are opt-in:

```bash
FABLE_REAL_GPU_TESTS=1 python -m pytest tests/test_hardware_integration.py -q
```
