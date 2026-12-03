"""Modal serverless GPU deployment for FABLE.

Deploy with:
    pip install modal
    modal setup
    modal deploy modal_app.py

Optional GPU override at deploy time (e.g. T4, L4, A10G, A100):
    FABLE_MODAL_GPU=L4 modal deploy modal_app.py
"""

from __future__ import annotations

import os
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parent
GPU_TYPE = os.environ.get("FABLE_MODAL_GPU", "T4")

app = modal.App("fable")
volume = modal.Volume.from_name("fable-state", create_if_missing=True)

IGNORE_PATTERNS = [
    ".venv/**",
    "venv/**",
    ".git/**",
    ".pytest_cache/**",
    "**/__pycache__/**",
    "**/*.pyc",
    "frontend/node_modules/**",
    "data/**",
    "cache/**",
    "reports/**",
    "outputs/**",
    "videos/**",
    "backups/**",
    "Capstone_Submission/**",
    "old_fable/**",
    "*.zip",
    "*.sha256",
    "*.whl",
    "fable.db*",
]

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("build-essential", "git")
    .uv_pip_install(
        "torch>=2.3",
        "triton>=3.0",
        "fastapi>=0.110",
        "uvicorn>=0.24",
        "pydantic>=2.0",
        "psutil>=5.9",
        "transformers>=4.40",
        "accelerate>=0.30",
    )
    .env(
        {
            "PYTHONPATH": "/app",
            "FABLE_DEPLOYMENT": "remote",
            "FABLE_CACHE_DIR": "/vol/cache",
            "FABLE_DATA_DIR": "/vol/data",
            "FABLE_REPORTS_DIR": "/vol/reports",
            "HF_HOME": "/vol/hf_cache",
        }
    )
    .add_local_dir(
        ROOT,
        remote_path="/app",
        ignore=IGNORE_PATTERNS,
    )
)


@app.function(
    image=image,
    gpu=GPU_TYPE,
    volumes={"/vol": volume},
    min_containers=0,
    max_containers=1,
    scaledown_window=180,
    timeout=600,
)
@modal.concurrent(max_inputs=16)
@modal.asgi_app()
def web():
    for folder in ("/vol/cache", "/vol/data", "/vol/reports", "/vol/hf_cache"):
        Path(folder).mkdir(parents=True, exist_ok=True)

    from fable.api.app import create_app

    return create_app()
