"""Environment diagnosis for installation, execution and research use.

``fable doctor`` answers three separate questions and never conflates them:

* Can this installation run at all? (imports, database, data directory)
* Can it execute FABLE's Triton kernels? (CUDA device, NVIDIA vendor, Triton)
* Is that execution supported or merely detected? A GPU is reported
  ``available_unverified`` until FABLE's own compilation record verifies it;
  torch detecting a device is not evidence of support.
"""

from __future__ import annotations

import os
import platform
import shutil
import sys
from datetime import datetime, timezone
from importlib import metadata

from fable import __version__
from fable.config import settings

DOCTOR_SCHEMA = "fable.doctor/1"

OK = "ok"
WARNING = "warning"
SUPPORTED = "supported"
AVAILABLE_UNVERIFIED = "available_unverified"
UNSUPPORTED = "unsupported"
MISSING_OPTIONAL = "missing_optional"
UNAVAILABLE = "unavailable"


def _check(check_id: str, status: str, detail: str, **evidence) -> dict:
    return {"check": check_id, "status": status, "detail": detail, "evidence": evidence}


def _python_check() -> dict:
    version = platform.python_version()
    supported = sys.version_info >= (3, 10)
    return _check(
        "python_runtime",
        OK if supported else UNSUPPORTED,
        f"Python {version} at {sys.executable}"
        if supported
        else f"Python {version} is older than the supported 3.10 minimum.",
        version=version,
        executable=sys.executable,
    )


def _package_check() -> dict:
    parent = os.path.basename(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))).lower()
    installed = parent in {"site-packages", "dist-packages"}
    source = "site-packages" if installed else "the source checkout"
    return _check(
        "fable_package",
        OK,
        f"FABLE {__version__} imported from {source}.",
        version=__version__,
        module_path=__file__,
        installed=installed,
    )


def _distribution_check() -> dict:
    try:
        installed = metadata.version("fable-kernel-toolkit")
    except metadata.PackageNotFoundError:
        return _check(
            "distribution_metadata",
            WARNING,
            "FABLE runs from a source checkout; no installed distribution metadata was found.",
            distribution="fable-kernel-toolkit",
        )
    return _check(
        "distribution_metadata",
        OK,
        f"Installed distribution fable-kernel-toolkit {installed}.",
        distribution="fable-kernel-toolkit",
        version=installed,
    )


def _torch_checks(snapshot) -> list[dict]:
    software = snapshot.software
    checks = [
        _check(
            "pytorch",
            OK if software.torch_version else UNAVAILABLE,
            f"PyTorch {software.torch_version}"
            + (f" (CUDA {software.torch_cuda_build})" if software.torch_cuda_build else " (CPU build)"),
            version=software.torch_version,
            cuda_build=software.torch_cuda_build,
            hip_build=software.torch_hip_build,
        )
    ]
    if software.cuda_available and software.cuda_device_count:
        checks.append(
            _check(
                "cuda_runtime",
                OK,
                f"{software.cuda_device_count} CUDA device(s) reported by PyTorch.",
                device_count=software.cuda_device_count,
            )
        )
    else:
        checks.append(
            _check(
                "cuda_runtime",
                UNAVAILABLE,
                "No CUDA device is available to PyTorch on this installation. "
                "History, explanation, prediction, research, impact, export and import work; "
                "kernel execution and reproduction do not.",
                device_count=software.cuda_device_count,
            )
        )
    if software.driver_version:
        checks.append(
            _check(
                "nvidia_driver",
                OK,
                f"NVIDIA driver {software.driver_version} reported.",
                driver_version=software.driver_version,
            )
        )
    else:
        checks.append(
            _check(
                "nvidia_driver",
                UNAVAILABLE,
                "No NVIDIA driver version was reported; GPU execution is unavailable.",
            )
        )
    return checks


def _device_checks(snapshot) -> list[dict]:
    devices = list(snapshot.devices or [])
    cuda_devices = [d for d in devices if d.device_type == "cuda"]
    if not cuda_devices:
        return [
            _check(
                "gpu_identity",
                UNAVAILABLE,
                "No CUDA GPU was detected. Unavailable values are reported as unknown, never filled in.",
            )
        ]
    device = cuda_devices[0]
    identity = _check(
        "gpu_identity",
        AVAILABLE_UNVERIFIED,
        f"{device.name or 'Unrecognised CUDA device'} detected "
        f"(compute capability {device.compute_capability or 'unknown'}, "
        f"{device.multiprocessor_count or 'unknown'} SMs). "
        "Detection is not a support claim.",
        device_id=device.device_id,
        name=device.name,
        vendor=device.vendor,
        compute_capability=device.compute_capability,
        multiprocessor_count=device.multiprocessor_count,
        total_memory_bytes=device.total_memory_bytes,
    )
    return [identity]


def _triton_check(snapshot) -> dict:
    software = snapshot.software
    if software.triton_installed:
        return _check(
            "triton",
            OK,
            f"Triton {software.triton_version or 'version unknown'} is installed.",
            version=software.triton_version,
        )
    return _check(
        "triton",
        MISSING_OPTIONAL,
        "Triton is not installed. It is only required for FABLE kernel execution and reproduction; "
        "install the GPU extra with: pip install -e \".[gpu]\".",
    )


def _kernel_support_check(snapshot) -> dict:
    software = snapshot.software
    cuda_devices = [d for d in (snapshot.devices or []) if d.device_type == "cuda"]
    if not cuda_devices:
        return _check(
            "kernel_execution",
            UNAVAILABLE,
            "No CUDA device: FABLE Triton kernels cannot execute here.",
        )
    device = cuda_devices[0]
    if (device.vendor or "").upper() != "NVIDIA":
        return _check(
            "kernel_execution",
            UNSUPPORTED,
            f"Device vendor is {device.vendor or 'unknown'}. FABLE's Triton kernels are only "
            "validated on NVIDIA CUDA; this backend is untested.",
            vendor=device.vendor,
        )
    if not software.triton_installed:
        return _check(
            "kernel_execution",
            MISSING_OPTIONAL,
            f"{device.name or 'CUDA device'} detected, but Triton is not installed.",
            device=device.device_id,
        )
    if device.triton_status == "verified":
        status = SUPPORTED
        detail = (
            f"{device.name or 'CUDA device'} is verified by a FABLE compilation recorded on this "
            "device; execution is supported."
        )
    else:
        status = AVAILABLE_UNVERIFIED
        detail = (
            f"{device.name or 'CUDA device'} and Triton are present, but no FABLE kernel has been "
            "compiled on this device yet. Run one benchmark to verify it."
        )
    return _check("kernel_execution", status, detail, device=device.device_id, triton_status=device.triton_status)


def _database_check() -> dict:
    from fable import store

    try:
        report = store.integrity_report()
    except Exception as exc:  # a broken database must be a diagnosis, not a crash
        return _check(
            "database",
            UNAVAILABLE,
            f"Database at {store.db_path()} could not be opened: {type(exc).__name__}: {exc}",
            path=str(store.db_path()),
        )
    healthy = report["integrity"] == "ok" and report["orphan_evidence"] == 0
    return _check(
        "database",
        OK if healthy else WARNING,
        f"{report['experiments']} experiment(s), {report['evidence_rows']} evidence row(s), "
        f"schema {report['schema_versions']}, integrity {report['integrity']}. "
        f"{report['imported_experiments']} imported record(s).",
        **report,
    )


def _installation_check() -> dict:
    from fable.core.identity import installation_identity

    identity = installation_identity()
    if identity.get("installation_id"):
        return _check(
            "installation_identity",
            OK,
            f"Installation {identity['installation_id']} ({identity.get('source')}).",
            installation_id=identity["installation_id"],
            source=identity.get("source"),
            path=identity.get("path"),
        )
    return _check(
        "installation_identity",
        WARNING,
        f"No installation identity could be persisted: {identity.get('error')}",
        error=identity.get("error"),
    )


def _data_dir_check() -> dict:
    path = settings.data_dir
    try:
        path.mkdir(parents=True, exist_ok=True)
        writable = os.access(path, os.W_OK)
    except OSError as exc:
        return _check(
            "data_directory",
            UNAVAILABLE,
            f"Data directory {path} is not usable: {type(exc).__name__}: {exc}",
            path=str(path),
        )
    return _check(
        "data_directory",
        OK if writable else UNAVAILABLE,
        f"Data directory {path} is {'writable' if writable else 'not writable'}.",
        path=str(path),
        writable=writable,
    )


def _frontend_check() -> dict:
    dist = settings.root / "frontend" / "dist" / "index.html"
    if dist.exists():
        return _check("dashboard_build", OK, f"Dashboard build present at {dist}.", path=str(dist))
    return _check(
        "dashboard_build",
        MISSING_OPTIONAL,
        "No dashboard build found. The API works without it; build the frontend "
        "from a source checkout with \"npm --prefix frontend run build\".",
        path=str(dist),
    )


def _optional_packages_check() -> dict:
    try:
        import transformers  # noqa: F401
    except Exception:
        return _check(
            "model_runtime",
            MISSING_OPTIONAL,
            "transformers is not installed; the local model chat feature is unavailable. "
            "Install the UI extra with: pip install -e \".[ui]\".",
        )
    return _check(
        "model_runtime",
        OK,
        f"transformers {getattr(transformers, '__version__', 'installed')} is available.",
        version=getattr(transformers, "__version__", None),
    )


def diagnose() -> dict:
    """Run every check and summarise what this installation can actually do."""
    from fable.hardware import hardware_snapshot

    try:
        snapshot = hardware_snapshot(refresh=True)
        issues = [issue.as_dict() for issue in snapshot.issues]
    except Exception as exc:  # diagnostics must survive a broken probe
        snapshot = None
        issues = [
            {
                "code": "probe_failed",
                "severity": "error",
                "message": f"Hardware probe failed: {type(exc).__name__}: {exc}",
                "details": {},
            }
        ]

    checks: list[dict] = [_python_check(), _package_check(), _distribution_check()]
    checks.append(
        _check(
            "operating_system",
            OK,
            f"{platform.system()} {platform.release()} ({platform.machine()})",
            os=platform.system(),
            release=platform.release(),
            machine=platform.machine(),
        )
    )
    if snapshot is not None:
        checks.extend(_torch_checks(snapshot))
        checks.extend(_device_checks(snapshot))
        checks.append(_triton_check(snapshot))
        checks.append(_kernel_support_check(snapshot))
    else:
        checks.append(_check("pytorch", UNAVAILABLE, "Hardware probe failed; torch state unknown."))
    checks.extend([_database_check(), _installation_check(), _data_dir_check(), _frontend_check()])
    checks.append(_optional_packages_check())

    counts: dict[str, int] = {}
    for check in checks:
        counts[check["status"]] = counts.get(check["status"], 0) + 1
    execution_ready = any(check["check"] == "kernel_execution" and check["status"] in (SUPPORTED, AVAILABLE_UNVERIFIED) for check in checks)
    cpu_only_note = (
        "No CUDA device. Benchmark history, explanations, predictions, research records, "
        "impact estimates, archives and this diagnosis remain available; kernel execution "
        "and reproduction are reported unavailable rather than failed."
    )
    return {
        "schema": DOCTOR_SCHEMA,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "fable_version": __version__,
        "python_executable": sys.executable,
        "data_dir": str(settings.data_dir),
        "database": str(settings.data_dir / "fable.db"),
        "summary": {
            "mode": "cuda_execution" if execution_ready else "history_only",
            "execution_ready": execution_ready,
            "counts": counts,
            "notes": [] if execution_ready else [cpu_only_note],
        },
        "checks": checks,
        "issues": issues,
        "disk_free_bytes": shutil.disk_usage(settings.data_dir).free if settings.data_dir.exists() else None,
    }


def render_text(report: dict) -> str:
    lines = [
        f"FABLE doctor — {report['fable_version']}",
        f"Mode: {report['summary']['mode']}   database: {report['database']}",
        "",
    ]
    width = max(len(check["check"]) for check in report["checks"])
    for check in report["checks"]:
        lines.append(f"  {check['check']:<{width}}  {check['status']:<20} {check['detail']}")
    lines.append("")
    for note in report["summary"]["notes"]:
        lines.append(f"  note: {note}")
    for issue in report["issues"]:
        lines.append(f"  probe {issue.get('severity')}: {issue.get('message')}")
    return "\n".join(lines)
