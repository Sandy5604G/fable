"""Guard: shipped surfaces may not name hardware or assert fixed capacities.

Only a runtime probe may report a device model, memory size, compute
capability, driver or device index. Documentation and UI show whatever the
probe returned, never a value copied from the machine that was used during
development. Test fixtures under ``tests/`` and the frozen ``legacy/`` tree are
excluded on purpose.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]

SCAN_ROOTS = [ROOT / "fable", ROOT / "frontend" / "src", ROOT / "README.md", ROOT / "docs"]
EXCLUDED_PARTS = {"__pycache__", "node_modules", "dist", "legacy", "tests", "cache", "data"}
SUFFIXES = {".py", ".ts", ".tsx", ".md"}

PATTERNS = {
    "GPU model name": r"\b(?:GeForce|RTX|GTX|Tesla|Quadro|Radeon|Instinct|H100|H200|A100|A30|A10G|V100|L40S)\b|\bL4\b",
    "compute capability literal": r"compute capability\s+\d+\.\d+",
    "capacity tied to hardware": (
        r"\b\d+(?:\.\d+)?\s?(?:GB|GiB)\b[^\n]{0,30}\b(?:VRAM|GPU|laptop|graphics)\b"
        r"|\b(?:VRAM|GPU|laptop|graphics)\b[^\n]{0,30}\b\d+(?:\.\d+)?\s?(?:GB|GiB)\b"
    ),
    "driver version literal": r"\bdriver\s+\d+\.\d+",
    "literal device index": r"\bcuda:\d+(?![\d.])",
}


def _files() -> list[Path]:
    files: list[Path] = []
    for root in SCAN_ROOTS:
        if root.is_file():
            files.append(root)
            continue
        for path in root.rglob("*"):
            if path.is_file() and path.suffix in SUFFIXES and not (EXCLUDED_PARTS & set(path.parts)):
                files.append(path)
    return files


@pytest.mark.parametrize("label,pattern", sorted(PATTERNS.items()))
def test_no_static_hardware_literals(label: str, pattern: str) -> None:
    regex = re.compile(pattern)
    offenders = []
    for path in _files():
        for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            if regex.search(line):
                offenders.append(f"{path.relative_to(ROOT)}:{number}: {line.strip()}")
    assert not offenders, f"{label} is hardcoded in shipped surfaces:\n" + "\n".join(offenders)


def test_legacy_config_holds_no_hardware_claims() -> None:
    import json

    config = json.loads((ROOT / "config.json").read_text(encoding="utf-8"))
    for key in ("gpu", "target_speedup", "device"):
        assert key not in config, f"config.json still carries a hardware claim: {key}"


def test_runtime_state_is_gitignored() -> None:
    ignore = (ROOT / ".gitignore").read_text(encoding="utf-8").splitlines()
    entries = {line.strip().rstrip("/") for line in ignore if line.strip() and not line.startswith("#")}
    for directory in ("cache", "data"):
        assert directory in entries, (
            f"{directory}/ holds probe output (device names, versions) and must not be published"
        )
