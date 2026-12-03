"""Background job manager for long-running GPU work.

All jobs run on a single worker thread: concurrent autotuning sweeps share one
device's memory and compile cache, so serialising them is a correctness/memory
decision, not a throughput compromise.
"""

from __future__ import annotations

import threading
import traceback
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Callable


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def classify_error(exc: Exception) -> dict:
    """Map a raised exception to the documented structured error categories."""
    from fable.core.errors import (
        BackendUnavailableError,
        CompilationError,
        CorrectnessError,
        FableError,
    )

    message = f"{type(exc).__name__}: {exc}"
    lowered = str(exc).lower()
    if isinstance(exc, BackendUnavailableError):
        code, action = "backend_unavailable", "Select another probed device or install the required backend."
    elif isinstance(exc, CompilationError):
        code, action = "kernel_compilation_failed", "Inspect the traceback and try a different candidate configuration."
    elif isinstance(exc, CorrectnessError):
        code, action = "correctness_failed", "Do not use this candidate; inspect the numerical metrics."
    elif isinstance(exc, TimeoutError):
        code, action = "benchmark_timeout", "Reduce repetitions or candidate count."
    elif isinstance(exc, MemoryError) or "out of memory" in lowered:
        code, action = "insufficient_memory", "Reduce the workload dimensions or free memory on the selected device."
    elif isinstance(exc, ValueError):
        code, action = "invalid_configuration", "Check the request dimensions, dtype and device."
    elif isinstance(exc, FableError):
        code, action = "optimization_failed", "Inspect the message; the pipeline stage reported its own failure."
    else:
        code, action = "internal_error", "Check the server log and the traceback."

    return {
        "code": code,
        "message": message,
        "exception": type(exc).__name__,
        "fallback_available": False,
        "fallback": None,
        "suggested_action": action,
    }


@dataclass
class Job:
    id: str
    kind: str
    status: str = "queued"  # queued | running | succeeded | failed
    created_at: str = field(default_factory=_now)
    started_at: str | None = None
    finished_at: str | None = None
    progress: float = 0.0
    message: str | None = None
    result: Any = None
    error: str | None = None
    error_code: str | None = None
    error_detail: dict | None = None
    traceback: str | None = None

    def as_dict(self, include_result: bool = True) -> dict:
        payload = {
            "id": self.id,
            "kind": self.kind,
            "status": self.status,
            "created_at": self.created_at,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "progress": self.progress,
            "message": self.message,
            "error": self.error,
            "error_code": self.error_code,
            "error_detail": self.error_detail,
        }
        if include_result:
            payload["result"] = self.result
        return payload


class JobManager:
    def __init__(self, max_workers: int = 1):
        self._jobs: dict[str, Job] = {}
        self._lock = threading.Lock()
        self._executor = ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="fable-job")

    def submit(self, kind: str, fn: Callable[[Job], Any]) -> Job:
        job = Job(id=uuid.uuid4().hex[:12], kind=kind)
        with self._lock:
            self._jobs[job.id] = job
        self._executor.submit(self._run, job, fn)
        return job

    def _run(self, job: Job, fn: Callable[[Job], Any]) -> None:
        job.status = "running"
        job.started_at = _now()
        try:
            job.result = fn(job)
            job.status = "succeeded"
            job.progress = 1.0
        except Exception as exc:  # surfaced to the client, never swallowed
            job.status = "failed"
            job.error = f"{type(exc).__name__}: {exc}"
            job.error_detail = classify_error(exc)
            job.error_code = job.error_detail["code"]
            job.traceback = traceback.format_exc(limit=8)
        finally:
            job.finished_at = _now()

    def get(self, job_id: str) -> Job | None:
        with self._lock:
            return self._jobs.get(job_id)

    def list(self, limit: int = 25) -> list[Job]:
        with self._lock:
            return list(self._jobs.values())[-limit:][::-1]

    def update(self, job: Job, *, progress: float | None = None, message: str | None = None) -> None:
        if progress is not None:
            job.progress = max(0.0, min(1.0, progress))
        if message is not None:
            job.message = message

    def cancel(self, job_id: str) -> bool:
        # ThreadPoolExecutor cannot interrupt a running CUDA kernel; report honestly.
        with self._lock:
            job = self._jobs.get(job_id)
        if job is None or job.status in {"succeeded", "failed"}:
            return False
        job.message = "Cancellation requested; running GPU work cannot be interrupted and will finish."
        return False

    def shutdown(self) -> None:
        self._executor.shutdown(wait=False, cancel_futures=True)


jobs = JobManager()
