"""Runtime configuration for FABLE.

Configuration is intentionally small and explicit. Paths are resolved relative
to the repository root so that the CLI, API server and tests share the same
cache and experiment database.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _env_bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    if raw is None:
        return default
    try:
        return int(raw)
    except ValueError:
        return default


@dataclass
class Settings:
    root: Path = ROOT
    device: str = os.environ.get("FABLE_DEVICE", "auto")
    cache_dir: Path = field(default_factory=lambda: Path(os.environ.get("FABLE_CACHE_DIR", ROOT / "cache")))
    data_dir: Path = field(default_factory=lambda: Path(os.environ.get("FABLE_DATA_DIR", ROOT / "data")))
    reports_dir: Path = field(default_factory=lambda: Path(os.environ.get("FABLE_REPORTS_DIR", ROOT / "reports")))

    # Autotuning defaults. Memory safety is enforced against detected free memory,
    # never against a hardcoded VRAM capacity.
    autotune_warmup: int = _env_int("FABLE_WARMUP", 10)
    autotune_reps: int = _env_int("FABLE_REPS", 30)
    autotune_max_candidates: int = _env_int("FABLE_MAX_CANDIDATES", 24)
    autotune_timeout_s: float = float(os.environ.get("FABLE_AUTOTUNE_TIMEOUT", "600"))
    memory_safety_fraction: float = float(os.environ.get("FABLE_MEMORY_SAFETY", "0.85"))
    allow_cpu_fallback: bool = _env_bool("FABLE_ALLOW_CPU_FALLBACK", True)
    deployment: str | None = os.environ.get("FABLE_DEPLOYMENT") or None

    # API limits. These are service-safety bounds configurable per deployment;
    # they are not hardware properties and never imply a device capacity.
    api_max_benchmark_m: int = _env_int("FABLE_MAX_M", 8192)
    api_max_benchmark_k: int = _env_int("FABLE_MAX_K", 8192)
    api_max_benchmark_h: int = _env_int("FABLE_MAX_H", 8192)
    api_max_benchmark_n: int = _env_int("FABLE_MAX_N", 8192)
    api_max_batch: int = _env_int("FABLE_MAX_BATCH", 4096)
    api_max_seq: int = _env_int("FABLE_MAX_SEQ", 8192)
    api_max_workload_bytes: int = _env_int("FABLE_MAX_WORKLOAD_BYTES", 1_000 * 2**20)
    api_max_source_chars: int = _env_int("FABLE_MAX_SOURCE_CHARS", 100_000)

    # Model integration.
    qwen_model_id: str = os.environ.get("FABLE_QWEN_MODEL", "Qwen/Qwen2.5-0.5B-Instruct")
    allow_model_download: bool = _env_bool("FABLE_ALLOW_DOWNLOAD", True)
    hf_token: str | None = os.environ.get("HF_TOKEN")

    # Numerical tolerances keyed by normalized dtype name.
    tolerance: dict = field(
        default_factory=lambda: {
            "float32": {"rtol": 1e-4, "atol": 1e-4},
            "float16": {"rtol": 2e-2, "atol": 2e-2},
            "bfloat16": {"rtol": 3e-2, "atol": 3e-2},
        }
    )

    def ensure_dirs(self) -> None:
        for path in (self.cache_dir, self.data_dir, self.reports_dir):
            path.mkdir(parents=True, exist_ok=True)

    def as_dict(self) -> dict:
        return {
            "root": str(self.root),
            "device": self.device,
            "cache_dir": str(self.cache_dir),
            "data_dir": str(self.data_dir),
            "reports_dir": str(self.reports_dir),
            "autotune_warmup": self.autotune_warmup,
            "autotune_reps": self.autotune_reps,
            "autotune_max_candidates": self.autotune_max_candidates,
            "memory_safety_fraction": self.memory_safety_fraction,
            "allow_cpu_fallback": self.allow_cpu_fallback,
            "deployment": self.deployment,
            "api_limits": {
                "max_m": self.api_max_benchmark_m,
                "max_k": self.api_max_benchmark_k,
                "max_h": self.api_max_benchmark_h,
                "max_n": self.api_max_benchmark_n,
                "max_batch": self.api_max_batch,
                "max_seq": self.api_max_seq,
                "max_workload_bytes": self.api_max_workload_bytes,
                "max_source_chars": self.api_max_source_chars,
            },
            "qwen_model_id": self.qwen_model_id,
            "allow_model_download": self.allow_model_download,
        }


settings = Settings()
settings.ensure_dirs()
