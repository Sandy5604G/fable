"""Run real FABLE CLI commands and Python SDK calls and save exact outputs for the narrated demo."""

from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
VENV_PY = str(ROOT / ".venv" / "Scripts" / "python.exe")
OUT_JSON = ROOT / "outputs" / "videos" / "cli_sdk_recordings.json"

CLI_DEMOS = [
    ("doctor", [VENV_PY, "-m", "fable.cli", "doctor"], "python -m fable.cli doctor"),
    ("info", [VENV_PY, "-m", "fable.cli", "info"], "python -m fable.cli info"),
    ("templates", [VENV_PY, "-m", "fable.cli", "templates"], "python -m fable.cli templates"),
    ("analyze_gelu", [VENV_PY, "-m", "fable.cli", "analyze", "--template", "gelu_mlp", "--seq", "512"], "python -m fable.cli analyze --template gelu_mlp --seq 512"),
    ("analyze_normed", [VENV_PY, "-m", "fable.cli", "analyze", "--template", "normed_residual", "--seq", "128"], "python -m fable.cli analyze --template normed_residual --seq 128"),
    ("analyze_swiglu", [VENV_PY, "-m", "fable.cli", "analyze", "--template", "swiglu_mlp", "--seq", "256"], "python -m fable.cli analyze --template swiglu_mlp --seq 256"),
    ("optimize_gelu", [VENV_PY, "-m", "fable.cli", "optimize", "--template", "gelu_mlp", "--batch", "2", "--seq", "64", "--strategy", "grid", "--trials", "4", "--warmup", "5", "--reps", "15"], "python -m fable.cli optimize --template gelu_mlp --batch 2 --seq 64 --strategy grid --trials 4"),
    ("explain_12", [VENV_PY, "-m", "fable.cli", "explain", "12"], "python -m fable.cli explain 12"),
    ("export_zip", [VENV_PY, "-m", "fable.cli", "export", "outputs/fable-demo-archive.zip", "--overwrite"], "python -m fable.cli export outputs\\fable-demo-archive.zip --overwrite"),
    ("import_dry", [VENV_PY, "-m", "fable.cli", "import", "outputs/fable-demo-archive.zip", "--dry-run"], "python -m fable.cli import outputs\\fable-demo-archive.zip --dry-run"),
    ("reproduce_12", [VENV_PY, "-m", "fable.cli", "reproduce", "12", "--compare-only"], "python -m fable.cli reproduce 12 --compare-only"),
]

SDK_SCRIPT = '''import torch
import fable
from fable.hardware import hardware_snapshot

snap = hardware_snapshot().as_dict()
print("Device:", snap["selection"]["selected_device"], "| Triton:", snap["capabilities"]["backends"]["triton_cuda"]["status"])

model = torch.nn.Sequential(
    torch.nn.Linear(1024, 2048),
    torch.nn.GELU(),
    torch.nn.Linear(2048, 1024),
).cuda()
x = torch.randn(4, 128, 1024, device="cuda")

analysis = fable.analyze(model, example_inputs=(x,))
summary = analysis.as_dict()["summary"]
print("Analyze summary:", summary["decision"], "| pattern:", summary["best_pattern"], "| ops:", summary["op_count"])

optimized = fable.optimize(model, example_inputs=(x,), strategy="grid", max_candidates=4, warmup=5, reps=15)
print("Optimized:", repr(optimized))
print("Executable:", optimized.executable, "| Verified:", optimized.verified)
if optimized.executable:
    y = optimized(x)
    print("Output shape:", tuple(y.shape), "dtype:", y.dtype)
'''


def main() -> None:
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    results: dict[str, dict] = {}
    for key, cmd, display in CLI_DEMOS:
        t0 = time.perf_counter()
        proc = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True, encoding="utf-8", errors="replace")
        dt = time.perf_counter() - t0
        out = (proc.stdout or "")
        if proc.stderr and proc.returncode != 0:
            out += "\n" + proc.stderr
        results[key] = {
            "command": display,
            "returncode": proc.returncode,
            "duration_s": round(dt, 2),
            "output": out.strip(),
        }
        print(f"[{key}] rc={proc.returncode} {dt:.2f}s lines={len(out.splitlines())}")

    t0 = time.perf_counter()
    proc = subprocess.run([VENV_PY, "-c", SDK_SCRIPT], cwd=str(ROOT), capture_output=True, text=True, encoding="utf-8", errors="replace")
    dt = time.perf_counter() - t0
    results["sdk_demo"] = {
        "command": "python sdk_demo.py",
        "code": SDK_SCRIPT,
        "returncode": proc.returncode,
        "duration_s": round(dt, 2),
        "output": (proc.stdout or "").strip(),
    }
    print(f"[sdk_demo] rc={proc.returncode} {dt:.2f}s lines={len((proc.stdout or '').splitlines())}")
    OUT_JSON.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print("Saved:", OUT_JSON)


if __name__ == "__main__":
    main()
