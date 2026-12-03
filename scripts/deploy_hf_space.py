"""Stage and upload FABLE to a Hugging Face Docker Space (CPU Basic, port 7860).

Usage:
    pip install huggingface_hub
    huggingface-cli login   # or set HF_TOKEN env var
    python scripts/deploy_hf_space.py --repo-id YOUR_HF_USERNAME/fable
"""

from __future__ import annotations

import argparse
import os
import shutil
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

SKIP_DIRS = {
    ".git",
    ".venv",
    "venv",
    "env",
    ".pytest_cache",
    "__pycache__",
    "node_modules",
    "build",
    "dist",
    "cache",
    "data",
    "reports",
    "outputs",
    "videos",
    "backups",
    "Capstone_Submission",
    "old_fable",
}

SKIP_SUFFIXES = {".pyc", ".pyo", ".zip", ".whl", ".sha256", ".sqlite3"}

HF_YAML_HEADER = """---
title: FABLE
emoji: ⚡
colorFrom: slate
colorTo: cyan
sdk: docker
app_port: 7860
---

"""


def _copy_project(staging: Path) -> None:
    for item in ROOT.iterdir():
        name = item.name
        if name in SKIP_DIRS or name.startswith("fable.db") or name.endswith(".egg-info"):
            continue
        if item.is_dir():
            if name == "frontend":
                dst_fe = staging / "frontend"
                dst_fe.mkdir(parents=True, exist_ok=True)
                for sub in item.iterdir():
                    if sub.name == "node_modules":
                        continue
                    if sub.is_dir():
                        shutil.copytree(sub, dst_fe / sub.name, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
                    else:
                        shutil.copy2(sub, dst_fe / sub.name)
            else:
                shutil.copytree(
                    item,
                    staging / name,
                    ignore=shutil.ignore_patterns("__pycache__", "*.pyc", ".pytest_cache"),
                )
        else:
            if item.suffix in SKIP_SUFFIXES or name.startswith("sync_opt") or name == "hist_tmp.json":
                continue
            shutil.copy2(item, staging / name)

    # Use the CPU Hugging Face Dockerfile as the Space's Dockerfile.
    shutil.copy2(ROOT / "Dockerfile.hf", staging / "Dockerfile")

    # Ensure frontend/dist exists so FastAPI serves the dashboard.
    dist_index = staging / "frontend" / "dist" / "index.html"
    if not dist_index.is_file():
        raise RuntimeError("frontend/dist/index.html is missing. Run `cd frontend && npm run build` first.")

    # Prepend Space metadata YAML to README.md inside the staging copy only.
    readme = (staging / "README.md").read_text(encoding="utf-8")
    if not readme.lstrip().startswith("---"):
        (staging / "README.md").write_text(HF_YAML_HEADER + readme, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Deploy FABLE to a Hugging Face Docker Space.")
    parser.add_argument("--repo-id", default="fable", help="Space name or owner/name (default: fable)")
    parser.add_argument("--private", action="store_true", help="Create the Space as private")
    args = parser.parse_args()

    try:
        from huggingface_hub import HfApi
    except ImportError as exc:
        raise SystemExit("Install huggingface_hub first: pip install huggingface_hub") from exc

    token = os.environ.get("HF_TOKEN")
    api = HfApi(token=token)
    repo_id = args.repo_id
    if "/" not in repo_id:
        owner = api.whoami()["name"]
        repo_id = f"{owner}/{repo_id}"
    api.create_repo(
        repo_id=repo_id,
        repo_type="space",
        space_sdk="docker",
        exist_ok=True,
        private=args.private,
    )

    with tempfile.TemporaryDirectory(prefix="fable_hf_") as tmp:
        staging = Path(tmp) / "space"
        staging.mkdir(parents=True, exist_ok=True)
        _copy_project(staging)
        print(f"Uploading FABLE Space files to https://huggingface.co/spaces/{repo_id} ...")
        api.upload_folder(
            folder_path=str(staging),
            repo_id=repo_id,
            repo_type="space",
            commit_message="Deploy FABLE v3.0.0 dashboard & CPU backend to HF Space",
        )

    owner, name = repo_id.split("/", 1)
    print(f"\nSpace page: https://huggingface.co/spaces/{repo_id}")
    print(f"Direct app: https://{owner.lower()}-{name.lower()}.hf.space")


if __name__ == "__main__":
    main()
