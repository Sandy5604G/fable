"""Static guard: the dashboard may not hardcode hardware facts.

The browser cannot see the backend's GPU, so every hardware string rendered by
the UI must arrive through `/api/v1/system/*`. These tests scan the source tree
instead of rendering React, which keeps them runnable on a CPU-only host.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

SRC = Path(__file__).resolve().parents[1] / "frontend" / "src"

pytestmark = pytest.mark.skipif(not SRC.is_dir(), reason="frontend sources are not present")

SOURCE_FILES = sorted(
    path for path in SRC.rglob("*") if path.suffix in {".ts", ".tsx"} and path.is_file()
)

FORBIDDEN = {
    "GPU model name": r"\b(?:H100|A100|H200|V100|A10G|L4|L40S|RTX|GTX|Tesla|Radeon|Arc\s+A\d)\b",
    "literal device index": r"[\"'`]cuda:\d+[\"'`]",
    "hardcoded vendor prefix strip": r"replace\(\s*[\"'`]NVIDIA\s",
    "browser GPU probe": r"navigator\.(?:gpu|userAgentData)",
}


def _files() -> list[Path]:
    assert SOURCE_FILES, "no TypeScript sources found"
    return SOURCE_FILES


@pytest.mark.parametrize("label,pattern", sorted(FORBIDDEN.items()))
def test_no_hardcoded_hardware_literals(label: str, pattern: str) -> None:
    regex = re.compile(pattern)
    offenders = []
    for path in _files():
        for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            if regex.search(line):
                offenders.append(f"{path.relative_to(SRC)}:{number}: {line.strip()}")
    assert not offenders, f"{label} found in frontend source:\n" + "\n".join(offenders)


def test_hardware_comes_from_the_backend_api() -> None:
    hook = (SRC / "hooks" / "useHardware.ts").read_text(encoding="utf-8")
    assert "/v1/system/hardware" in hook
    assert "/v1/system/device/select" in hook

    consumers = [
        path.name
        for path in _files()
        if "useHardware" in path.read_text(encoding="utf-8") and path.name != "useHardware.ts"
    ]
    assert {"App.tsx", "Compiler.tsx", "Hardware.tsx", "Overview.tsx"} <= set(consumers)


def test_layout_describes_the_backend_machine() -> None:
    app = (SRC / "App.tsx").read_text(encoding="utf-8")
    assert "snapshot.selection.selected_device" in app
    assert "capabilities.backends.triton_cuda" in app
    assert "deployment.execution_host" in app


def test_execution_plan_mode_is_rendered() -> None:
    compiler = (SRC / "pages" / "Compiler.tsx").read_text(encoding="utf-8")
    assert "executionPlan.mode" in compiler
    assert "execution_plan" in compiler
