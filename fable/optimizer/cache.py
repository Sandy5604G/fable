"""Autotune result cache (JSON file, process-locked).

Entries are scoped to the exact device and software stack that produced them.
A cached tuning result from a different GPU, driver or library version is never
reused: the key contains a runtime fingerprint and stale records are discarded.
"""

from __future__ import annotations

import json
import threading
from datetime import datetime, timezone

from fable.config import settings
from fable.core.device import get_gpu_info, triton_version

_LOCK = threading.Lock()
_CACHE_FILE = settings.cache_dir / "autotune.json"
CACHE_SCHEMA = 2


def _torch_versions() -> dict:
    try:
        import torch

        return {
            "torch": torch.__version__,
            "cuda_build": getattr(torch.version, "cuda", None),
            "hip_build": getattr(torch.version, "hip", None),
        }
    except Exception:
        return {"torch": None, "cuda_build": None, "hip_build": None}


def device_fingerprint() -> dict:
    """Identity of the execution environment a tuning result is valid for."""
    gpu = get_gpu_info()
    return {
        "device_id": gpu.device_id,
        "device_type": "cuda" if gpu.available else "cpu",
        "name": gpu.name,
        "vendor": gpu.vendor,
        "compute_capability": gpu.compute_capability,
        "driver_version": gpu.driver_version,
        "triton_version": triton_version(),
        **_torch_versions(),
    }


def make_key(kernel: str, dims: dict, dtype: str, activation: str | None, gated: bool) -> str:
    payload = {
        "schema": CACHE_SCHEMA,
        "kernel": kernel,
        "M": dims.get("M"),
        "K": dims.get("K"),
        "H": dims.get("H"),
        "N": dims.get("N"),
        "dtype": dtype,
        "activation": activation,
        "gated": gated,
        "fingerprint": device_fingerprint(),
    }
    return json.dumps(payload, sort_keys=True)


def _read() -> dict:
    if not _CACHE_FILE.exists():
        return {}
    try:
        with open(_CACHE_FILE, "r", encoding="utf-8") as handle:
            return json.load(handle)
    except Exception:
        return {}


def _write(data: dict) -> None:
    _CACHE_FILE.parent.mkdir(parents=True, exist_ok=True)
    tmp = _CACHE_FILE.with_suffix(".tmp")
    with open(tmp, "w", encoding="utf-8") as handle:
        json.dump(data, handle, indent=2)
    tmp.replace(_CACHE_FILE)


def lookup(key: str) -> dict | None:
    with _LOCK:
        entry = _read().get(key)
    if entry is None:
        return None
    if entry.get("schema") != CACHE_SCHEMA:
        return None
    return entry


def store(key: str, entry: dict) -> None:
    with _LOCK:
        data = _read()
        data[key] = {
            **entry,
            "schema": CACHE_SCHEMA,
            "fingerprint": device_fingerprint(),
            "cached_at": datetime.now(timezone.utc).isoformat(),
        }
        _write(data)


def invalidate_stale() -> int:
    """Drop records produced by another device or library version."""
    with _LOCK:
        data = _read()
        current = device_fingerprint()
        keep = {
            key: entry
            for key, entry in data.items()
            if entry.get("schema") == CACHE_SCHEMA and entry.get("fingerprint") == current
        }
        removed = len(data) - len(keep)
        if removed:
            _write(keep)
        return removed


def all_entries() -> dict:
    with _LOCK:
        return _read()


def clear() -> int:
    with _LOCK:
        data = _read()
        count = len(data)
        _write({})
        return count


def cache_path() -> str:
    return str(_CACHE_FILE)
