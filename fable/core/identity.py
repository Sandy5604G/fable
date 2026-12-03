"""Installation identity and hardware fingerprint.

The installation ID names one FABLE installation on one machine. It lives in a
file under the data directory so it survives restarts and is never derived from
hardware: reinstalling FABLE produces a new ID on the same machine.

The hardware fingerprint is the complement. It hashes hardware attributes only,
so two installations on the same machine share a fingerprint, while a different
GPU or CPU does not.
"""

from __future__ import annotations

import hashlib
import json
import os
import uuid
from datetime import datetime, timezone
from pathlib import Path

from fable.config import settings

INSTALLATION_SCHEMA = "fable.installation/1"
FINGERPRINT_SCHEMA = "fable.hardware_fingerprint/1"

# Deliberately excludes software versions (driver, CUDA, PyTorch): those change
# on the same hardware and are recorded separately in the environment snapshot.
FINGERPRINT_FIELDS = (
    "execution_host",
    "gpu_name",
    "gpu_vendor",
    "compute_capability",
    "gpu_multiprocessor_count",
    "gpu_total_memory_bytes",
    "cpu_name",
    "cpu_logical_cores",
    "cpu_total_memory_bytes",
)

_CACHE: dict[str, dict] = {}


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def installation_path() -> Path:
    return settings.data_dir / "installation.json"


def reset_identity_cache() -> None:
    """Forget the cached identity (used by tests and after a data-dir change)."""
    _CACHE.clear()


def _write(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    os.replace(tmp, path)


def _new_identity() -> dict:
    return {
        "schema": INSTALLATION_SCHEMA,
        "installation_id": str(uuid.uuid4()),
        "created_at": _now(),
    }


def _read(path: Path) -> tuple[dict | None, str | None]:
    """Return (payload, problem). ``problem`` describes why a file was rejected."""
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None, None
    except (OSError, ValueError) as exc:
        return None, f"unreadable installation file ({type(exc).__name__}: {exc})"
    if not isinstance(raw, dict):
        return None, "installation file is not a JSON object"
    try:
        uuid.UUID(str(raw.get("installation_id")))
    except (ValueError, TypeError):
        return None, "installation file has no valid UUID"
    payload = {
        "schema": INSTALLATION_SCHEMA,
        "installation_id": str(raw["installation_id"]),
        "created_at": raw.get("created_at"),
    }
    return payload, None


def installation_identity(*, refresh: bool = False) -> dict:
    """Return the persisted installation identity, creating it on first use.

    On a read or write failure the result carries ``installation_id: None`` and
    an ``error`` instead of inventing an identifier that would not persist.
    """
    path = installation_path()
    key = str(path)
    if not refresh and key in _CACHE:
        return dict(_CACHE[key])

    payload, problem = _read(path)
    result: dict
    if payload is not None:
        result = {**payload, "source": "file", "path": key}
    else:
        if problem is not None:
            preserved = path.with_name(
                f"installation.invalid-{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}.json"
            )
            try:
                os.replace(path, preserved)
            except OSError as exc:
                return {
                    "schema": INSTALLATION_SCHEMA,
                    "installation_id": None,
                    "error": f"{problem}; could not preserve the invalid file ({type(exc).__name__}: {exc})",
                    "path": key,
                }
        else:
            preserved = None
        payload = _new_identity()
        try:
            _write(path, payload)
        except OSError as exc:
            return {
                "schema": INSTALLATION_SCHEMA,
                "installation_id": None,
                "error": f"could not persist a new installation identity ({type(exc).__name__}: {exc})",
                "path": key,
            }
        result = {
            **payload,
            "source": "generated",
            "path": key,
            "reason": problem,
        }
        if preserved is not None:
            result["preserved_as"] = str(preserved)

    _CACHE[key] = dict(result)
    return dict(result)


def fingerprint_inputs(environment: dict) -> dict:
    return {name: (environment or {}).get(name) for name in FINGERPRINT_FIELDS}


def hardware_fingerprint(environment: dict) -> dict:
    """Hash the hardware attributes present in an environment snapshot.

    Returns ``{"schema", "hash", "inputs"}``; ``hash`` is None when the snapshot
    contains no hardware attributes at all, and then ``reason`` says so.
    """
    inputs = fingerprint_inputs(environment)
    if not any(value not in (None, "") for value in inputs.values()):
        return {
            "schema": FINGERPRINT_SCHEMA,
            "hash": None,
            "inputs": inputs,
            "reason": "The environment snapshot contains no hardware attributes to fingerprint.",
        }
    canonical = json.dumps(inputs, sort_keys=True, separators=(",", ":"), default=str)
    digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    return {"schema": FINGERPRINT_SCHEMA, "hash": digest, "inputs": inputs}
