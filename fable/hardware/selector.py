"""Device selection with a runtime override.

Selection is validated against devices that actually exist. ``auto`` prefers a
CUDA device with the most free memory (never "the first GPU by assumption"),
then falls back to CPU. Workloads are never split across devices.
"""

from __future__ import annotations

import threading

from fable.config import settings
from fable.core.errors import BackendUnavailableError
from fable.hardware.detector import probe_cuda_devices
from fable.hardware.models import DeviceInfo, Selection

_LOCK = threading.Lock()
_OVERRIDE: str | None = None


def set_override(requested: str | None) -> Selection:
    """Validate and persist an in-process device override (``None`` clears it)."""
    global _OVERRIDE
    with _LOCK:
        if requested is None or str(requested).strip().lower() in {"", "auto", "reset"}:
            _OVERRIDE = None
            return select("auto", reason_prefix="Override cleared; ")
        selection = select(requested)
        _OVERRIDE = selection.selected_device
        return selection


def get_override() -> str | None:
    return _OVERRIDE


def clear_override() -> None:
    global _OVERRIDE
    _OVERRIDE = None


def _device_ids() -> list[str]:
    devices = probe_cuda_devices()
    return [device.device_id for device in devices]


def _best_cuda(devices: list[DeviceInfo]) -> DeviceInfo | None:
    available = [d for d in devices if d.status == "available"]
    if not available:
        return None
    with_free = [d for d in available if d.free_memory_bytes is not None]
    if with_free:
        return max(with_free, key=lambda d: (d.free_memory_bytes, -int(d.device_id.split(":")[1])))
    return available[0]


def select(requested: str | None = None, *, reason_prefix: str = "") -> Selection:
    # "auto" means "let FABLE choose"; a runtime override made through the UI is
    # that choice, so it takes precedence over per-request defaults.
    if _OVERRIDE and (requested is None or str(requested).strip().lower() in {"", "auto"}):
        requested = _OVERRIDE
    raw = (requested if requested is not None else (_OVERRIDE or settings.device or "auto"))
    normalized = str(raw).strip().lower()
    devices = probe_cuda_devices()
    cuda_ids = [d.device_id for d in devices if d.status == "available"]
    candidates = ["cpu", *cuda_ids]

    if normalized in {"", "auto"}:
        best = _best_cuda(devices)
        if best is not None:
            reason = f"Auto-selected {best.device_id} because it reports the most free memory among {len(cuda_ids)} CUDA device(s)."
            return Selection("auto", best.device_id, reason_prefix + reason, False, candidates)
        return Selection(
            "auto",
            "cpu",
            reason_prefix + "No CUDA device passed probing; CPU PyTorch execution selected.",
            True,
            candidates,
        )

    if normalized == "cpu":
        return Selection("cpu", "cpu", reason_prefix + "CPU execution explicitly selected.", False, candidates)

    if normalized == "cuda":
        best = _best_cuda(devices)
        if best is None:
            raise BackendUnavailableError(
                "CUDA was requested but no CUDA device is usable in this process. "
                "Install a CUDA build of PyTorch with a working driver, or select CPU."
            )
        return Selection(
            "cuda",
            best.device_id,
            reason_prefix + f"'cuda' resolved to {best.device_id} (most free memory).",
            False,
            candidates,
        )

    if normalized.startswith("cuda:"):
        index_text = normalized.split(":", 1)[1]
        if not index_text.isdigit():
            raise BackendUnavailableError(f"Invalid CUDA device index in {requested!r}.")
        device_id = f"cuda:{int(index_text)}"
        if device_id not in cuda_ids:
            raise BackendUnavailableError(
                f"{device_id} is not an available CUDA device. Available: {', '.join(candidates)}."
            )
        return Selection(str(raw), device_id, reason_prefix + f"{device_id} explicitly selected.", False, candidates)

    raise BackendUnavailableError(
        f"Unsupported device {requested!r}. Use 'auto', 'cpu', 'cuda' or 'cuda:<index>'."
    )


def resolve(requested: str | None = None) -> str:
    if requested is not None:
        return select(requested).selected_device
    if _OVERRIDE:
        return _OVERRIDE
    return select(None).selected_device
