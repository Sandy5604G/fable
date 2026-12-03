"""Optional real-GPU integration checks.

These tests exercise the actual runtime and are skipped unless
``FABLE_REAL_GPU_TESTS=1``. The standard suite uses mocked probes instead.
"""

from __future__ import annotations

import os

import pytest

pytestmark = pytest.mark.skipif(
    os.environ.get("FABLE_REAL_GPU_TESTS") != "1",
    reason="Set FABLE_REAL_GPU_TESTS=1 to run checks against the real device.",
)


def test_hardware_snapshot_matches_runtime():
    import torch

    from fable.hardware import hardware_snapshot

    snapshot = hardware_snapshot(refresh=True)
    assert snapshot.capabilities["backends"]["pytorch_cpu"]["status"] == "available"
    if torch.cuda.is_available():
        assert snapshot.software.cuda_device_count == torch.cuda.device_count()
        assert any(device.device_type == "cuda" and device.status == "available" for device in snapshot.devices)
    else:
        assert snapshot.devices == []
        assert snapshot.selection.selected_device == "cpu"


def test_plan_matches_backend_availability():
    from fable.hardware import plan_execution

    plan = plan_execution(None, dtype="float32", required_bytes=1024 * 1024, requires_triton=True)
    if plan.mode == "triton_cuda":
        assert plan.backend == "triton"
        assert plan.feasible is True
    if plan.mode == "unsupported":
        assert plan.error is not None
