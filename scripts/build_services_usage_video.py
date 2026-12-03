"""Render FABLE 3.0.0 Services & User Guide demo video (1920x1080 MP4).

Uses Pillow + FFmpeg raw-RGB piping and embeds real dashboard captures from
docs/captures/final/. Run with C:\\Python314\\python.exe.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

W, H = 1920, 1080
FPS = 15

BG = (11, 17, 32)
GRID = (19, 29, 52)
CARD = (17, 24, 39)
CARD2 = (22, 33, 54)
BORDER = (51, 65, 85)
TXT = (248, 250, 252)
BODY = (226, 232, 240)
MUTED = (148, 163, 184)
CYAN = (56, 189, 248)
EMERALD = (52, 211, 153)
AMBER = (251, 191, 36)
ROSE = (251, 113, 133)
VIOLET = (139, 92, 246)
INDIGO = (99, 102, 241)

ROOT = Path(__file__).resolve().parent.parent
CAPTURES = ROOT / "docs" / "captures" / "final"
DEFAULT_OUT = ROOT / "outputs" / "videos" / "FABLE_Services_and_Usage_Guide.mp4"
FFMPEG_CANDIDATES = [
    r"D:\05_Software_Installers_and_Tools\Dev_Tools\ffmpeg-9.0.1-essentials_build\ffmpeg-9.0.1-essentials_build\bin\ffmpeg.exe",
    shutil.which("ffmpeg") or "",
]


def load_font(size: int, bold: bool = False, mono: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    if mono:
        paths = [r"C:\Windows\Fonts\consolab.ttf" if bold else r"C:\Windows\Fonts\consola.ttf"]
    else:
        paths = [
            r"C:\Windows\Fonts\segoeuib.ttf" if bold else r"C:\Windows\Fonts\segoeui.ttf",
            r"C:\Windows\Fonts\arialbd.ttf" if bold else r"C:\Windows\Fonts\arial.ttf",
        ]
    for p in paths:
        if os.path.exists(p):
            return ImageFont.truetype(p, size=size)
    return ImageFont.load_default()


F_HERO = load_font(62, bold=True)
F_TITLE = load_font(42, bold=True)
F_SUB = load_font(25, bold=False)
F_H2 = load_font(26, bold=True)
F_BODY = load_font(22, bold=False)
F_SMALL = load_font(19, bold=False)
F_TAG = load_font(18, bold=True)
F_MONO = load_font(20, mono=True)
F_MONO_SM = load_font(17, mono=True)


def make_base() -> Image.Image:
    img = Image.new("RGB", (W, H), BG)
    draw = ImageDraw.Draw(img)
    for x in range(0, W, 60):
        draw.line([(x, 0), (x, H)], fill=GRID, width=1)
    for y in range(0, H, 60):
        draw.line([(0, y), (W, y)], fill=GRID, width=1)
    return img


BASE_BG = make_base()


def draw_header(draw: ImageDraw.ImageDraw, badge: str, badge_color: tuple, title: str, subtitle: str, idx: int, total: int) -> None:
    draw.rounded_rectangle([60, 42, 290, 84], radius=10, fill=badge_color)
    draw.text((82, 51), badge, font=F_TAG, fill=(10, 15, 28))
    draw.text((1680, 50), f"Slide {idx} / {total}", font=F_BODY, fill=MUTED)
    draw.text((60, 102), title, font=F_TITLE, fill=TXT)
    draw.text((60, 158), subtitle, font=F_SUB, fill=MUTED)
    draw.line([(60, 204), (W - 60, 204)], fill=BORDER, width=2)


def draw_footer(draw: ImageDraw.ImageDraw, note: str) -> None:
    draw.line([(60, H - 72), (W - 60, H - 72)], fill=BORDER, width=1)
    draw.text((60, H - 52), "FABLE 3.0.0  ·  Fast Autonomous Block-Level Execution  ·  User & Services Guide", font=F_SMALL, fill=MUTED)
    draw.text((1260, H - 52), note, font=F_SMALL, fill=CYAN)


def wrap_text(draw: ImageDraw.ImageDraw, text: str, font: ImageFont.ImageFont, max_w: int) -> list[str]:
    words = text.split()
    lines, cur = [], ""
    for w in words:
        cand = f"{cur} {w}".strip()
        bbox = draw.textbbox((0, 0), cand, font=font)
        if bbox[2] - bbox[0] <= max_w:
            cur = cand
        else:
            if cur:
                lines.append(cur)
            cur = w
    if cur:
        lines.append(cur)
    return lines


def draw_card(draw: ImageDraw.ImageDraw, box: tuple[int, int, int, int], title: str, lines: list[str], accent: tuple = CYAN, mono: bool = False) -> None:
    x1, y1, x2, y2 = box
    draw.rounded_rectangle([x1, y1, x2, y2], radius=16, fill=CARD, outline=BORDER, width=2)
    draw.rounded_rectangle([x1, y1, x1 + 8, y2], radius=4, fill=accent)
    draw.text((x1 + 26, y1 + 18), title, font=F_H2, fill=accent)
    y = y1 + 60
    font = F_MONO_SM if mono else F_BODY
    max_w = (x2 - x1) - 48
    for item in lines:
        for ln in wrap_text(draw, item, font, max_w):
            if y > y2 - 34:
                break
            draw.text((x1 + 26, y), ln, font=font, fill=BODY)
            y += 28 if mono else 32
        y += 6


def paste_capture(img: Image.Image, draw: ImageDraw.ImageDraw, filename: str, box: tuple[int, int, int, int], caption: str) -> None:
    x1, y1, x2, y2 = box
    draw.rounded_rectangle([x1, y1, x2, y2], radius=14, fill=CARD2, outline=BORDER, width=2)
    path = CAPTURES / filename
    if path.exists():
        shot = Image.open(path).convert("RGB")
        avail_w = (x2 - x1) - 24
        avail_h = (y2 - y1) - 56
        scale = min(avail_w / shot.width, avail_h / shot.height)
        nw, nh = max(1, int(shot.width * scale)), max(1, int(shot.height * scale))
        shot_resized = shot.resize((nw, nh), Image.LANCZOS)
        px = x1 + (x2 - x1 - nw) // 2
        py = y1 + 12
        img.paste(shot_resized, (px, py))
    draw.text((x1 + 20, y2 - 36), caption, font=F_SMALL, fill=AMBER)


def render_slide(idx: int, total: int, spec: dict) -> Image.Image:
    img = BASE_BG.copy()
    draw = ImageDraw.Draw(img)
    kind = spec["kind"]

    if kind == "hero":
        draw.rounded_rectangle([60, 70, 310, 114], radius=12, fill=VIOLET)
        draw.text((84, 80), "FABLE 3.0.0", font=F_H2, fill=TXT)
        draw.text((60, 155), "FABLE Services & Complete User Guide", font=F_HERO, fill=TXT)
        draw.text((60, 240), "How to inspect hardware, analyze PyTorch models, run Triton kernels, and verify every claim", font=F_SUB, fill=CYAN)
        draw_card(draw, (60, 320, 930, 620), "What FABLE Is", [
            "Fast Autonomous Block-Level Execution: PyTorch-to-Triton kernel analysis, fusion, autotuning, benchmarking, and explanation toolkit.",
            "Exposes one core engine through 3 interfaces: CLI (14 commands), Python SDK, and FastAPI + 20-page React Dashboard.",
            "All runs persist to SQLite (data/fable.db) with environment snapshots and SHA-256 export manifests.",
        ], accent=CYAN)
        draw_card(draw, (960, 320, 1860, 620), "The Governing Rule", [
            "Report only what is true on the machine running the request.",
            "• Hardware is probed at runtime — never hardcoded.",
            "• Numerical allclose check runs BEFORE any timing is accepted.",
            "• Regressions and parity runs are stored & explained, never hidden.",
            "• CPU hosts run safely in history_only / analysis mode.",
        ], accent=EMERALD)
        draw_card(draw, (60, 650, 1860, 940), "What You Will Learn in This Video", [
            "1. All 9 Backend Services & Capabilities (Hardware, FX Capture, Planner, Triton, Correctness, Why Engine, Prediction, Impact, Repro)",
            "2. Daily Step-by-Step Usage: CLI Commands, Python SDK, and REST API (/api/v1/* + /api/docs)",
            "3. Live Dashboard Walkthrough: Command Center, Hardware, Compiler Studio, Why It Won or Lost, Atlas, Failures, Impact",
            "4. Real Stored Results & Reproducibility (RTX 2050 runs: 0.120x–0.991x, median 0.925x)",
        ], accent=AMBER)
        draw_footer(draw, "docs/SERVICES_AND_USAGE_GUIDE.md")
        return img

    draw_header(draw, spec["badge"], spec["color"], spec["title"], spec["subtitle"], idx, total)
    draw_footer(draw, spec.get("footer", "See docs/SERVICES_AND_USAGE_GUIDE.md"))

    if kind == "grid4":
        cards = spec["cards"]
        coords = [(60, 230, 935, 580), (965, 230, 1860, 580), (60, 610, 935, 960), (965, 610, 1860, 960)]
        for c, box in zip(cards, coords):
            draw_card(draw, box, c["title"], c["lines"], accent=c.get("accent", CYAN), mono=c.get("mono", False))
    elif kind == "two_col":
        draw_card(draw, (60, 230, 935, 960), spec["left"]["title"], spec["left"]["lines"], accent=spec["left"].get("accent", CYAN), mono=spec["left"].get("mono", False))
        draw_card(draw, (965, 230, 1860, 960), spec["right"]["title"], spec["right"]["lines"], accent=spec["right"].get("accent", EMERALD), mono=spec["right"].get("mono", False))
    elif kind == "shot_left":
        paste_capture(img, draw, spec["shot"], (60, 230, 1210, 960), spec["caption"])
        draw_card(draw, (1240, 230, 1860, 960), spec["side_title"], spec["side_lines"], accent=spec.get("accent", CYAN))
    elif kind == "two_shots":
        paste_capture(img, draw, spec["shot1"], (60, 230, 945, 760), spec["cap1"])
        paste_capture(img, draw, spec["shot2"], (975, 230, 1860, 760), spec["cap2"])
        draw_card(draw, (60, 785, 1860, 975), spec["bottom_title"], spec["bottom_lines"], accent=spec.get("accent", EMERALD))

    return img


SLIDES = [
    {"kind": "hero", "duration": 8},
    {
        "kind": "grid4", "badge": "SERVICES 1–4", "color": CYAN,
        "title": "Core Backend Services (Hardware, Capture, Planning, Execution)",
        "subtitle": "Modular pipeline from PyTorch FX graph capture to verified Triton kernel benchmarking",
        "duration": 9,
        "cards": [
            {"title": "1. Hardware Intelligence (fable/hardware)", "accent": CYAN, "lines": [
                "Probes CPU, RAM, OS, PyTorch, CUDA/HIP, and Triton status (unavailable / installed_untested / verified) at runtime.",
                "Selects devices via auto (most free VRAM) or explicit cuda:i override.",
            ]},
            {"title": "2. Capture & Pattern Matcher (fable/capture, ir)", "accent": INDIGO, "lines": [
                "Traces nn.Module with torch.fx + ShapeProp or Python AST.",
                "Lowers 8 patterns (Linear-GELU-Linear, SwiGLU, GEGLU, softmax, LayerNorm) & flags attention/KV-cache without unsafe lowering.",
            ]},
            {"title": "3. Planner & Roofline (fable/analysis, fusion)", "accent": AMBER, "lines": [
                "Estimates intermediate global-memory traffic saved & shared-memory footprint.",
                "Routes into 5 explicit modes: triton_cuda, pytorch_cuda, cpu_reference, analysis_only, or unsupported.",
            ]},
            {"title": "4. Compiler, Autotuner & Cache (compiler, optimizer)", "accent": EMERALD, "lines": [
                "Emits parameterised Triton kernels & prunes tile configs to probed shared-memory budget.",
                "Caches best configs keyed by hardware fingerprint + software stack.",
            ]},
        ],
    },
    {
        "kind": "grid4", "badge": "SERVICES 5–9", "color": VIOLET,
        "title": "Verification, Explanation, Research & Reproducibility Services",
        "subtitle": "Every measurement is gated by numerical correctness and backed by auditability",
        "duration": 9,
        "cards": [
            {"title": "5. Correctness Gate & Benchmark Harness", "accent": EMERALD, "lines": [
                "Enforces torch.allclose (rtol 1e-4 float32, 2e-2 float16) before accepting any speedup.",
                "Reports compile time, first-call latency, and steady-state latency separately.",
            ]},
            {"title": "6. Explanation Engine (Why It Won or Lost)", "accent": CYAN, "lines": [
                "Classifies outcomes (win / parity / regression) and tags causes: verified, inferred, suspected, unknown.",
                "Lists counter-tests not yet run and flags baseline-suspect anomalies.",
            ]},
            {"title": "7. Atlas, Failure Library, Prediction & Impact", "accent": AMBER, "lines": [
                "Experiment Atlas filters stored runs; Failure Library categorizes declines & gaps.",
                "Prediction Lab tracks pre-run expectations; Impact Explorer computes Amdahl & capacity projections.",
            ]},
            {"title": "8. Reproducibility & 9. Chat / Inference", "accent": VIOLET, "lines": [
                "fable export / import / reproduce packages SHA-256 verified zip archives with environment checks.",
                "Includes rule-based Terminal Chatbot + optional Qwen2.5-0.5B inference page.",
            ]},
        ],
    },
    {
        "kind": "two_col", "badge": "HOW TO USE: CLI", "color": EMERALD,
        "title": "Step 1 — Diagnostics, Analysis & Optimization via CLI",
        "subtitle": "Run from D:\\02_Coding_and_Projects\\AI_and_Machine_Learning\\Projects_Collection\\fable",
        "duration": 9,
        "left": {
            "title": "Setup & Inspection Commands", "accent": CYAN, "mono": True,
            "lines": [
                ".venv\\Scripts\\activate",
                "python -m fable.cli doctor",
                "  -> cuda_execution (GPU+Triton) or history_only (CPU)",
                "python -m fable.cli info",
                "  -> prints probed GPU, SMs, VRAM, torch, Triton, CPU",
                "python -m fable.cli templates",
                "  -> gelu_mlp, relu_mlp, swiglu_mlp, geglu_mlp,",
                "     normed_residual, attention_block, matmul_gelu",
            ],
        },
        "right": {
            "title": "Analyze, Optimize, Explain & Export", "accent": EMERALD, "mono": True,
            "lines": [
                "python -m fable.cli analyze --template gelu_mlp --seq 512",
                "python -m fable.cli optimize --template gelu_mlp --seq 512 --strategy grid",
                "python -m fable.cli benchmark --kernel fused_mlp --M 512 --K 1024 --H 2048 --N 1024",
                "python -m fable.cli explain 12",
                "python -m fable.cli report --format markdown",
                "python -m fable.cli export fable-archive.zip",
                "python -m fable.cli reproduce 12 --compare-only",
                "python -m fable.cli serve --host 127.0.0.1 --port 8000",
            ],
        },
    },
    {
        "kind": "two_col", "badge": "SDK & REST API", "color": INDIGO,
        "title": "Step 2 — Python SDK & FastAPI REST Endpoints",
        "subtitle": "All three interfaces invoke the same engine and persist to the same SQLite store",
        "duration": 9,
        "left": {
            "title": "Python SDK (fable/sdk.py)", "accent": CYAN, "mono": True,
            "lines": [
                "import torch, fable",
                "from fable.hardware import hardware_snapshot",
                "",
                "print(hardware_snapshot().as_dict())",
                "x = torch.randn(8, 512, 1024)",
                "rep = fable.analyze(model, example_inputs=(x,))",
                "opt = fable.optimize(model, example_inputs=(x,))",
                "print(opt.plan.decision, opt.executable, opt.verified)",
                "if opt.executable:",
                "    y = opt(x)",
                "    print(opt.benchmark())",
            ],
        },
        "right": {
            "title": "FastAPI Endpoints (/api/docs)", "accent": VIOLET, "mono": True,
            "lines": [
                "GET  /api/v1/system/hardware      (runtime probe)",
                "GET  /api/v1/system/capabilities  (backends & precision)",
                "POST /api/v1/system/device/select (auto or cuda:i)",
                "GET  /api/v1/system/plan          (feasibility preview)",
                "POST /api/v1/compiler/analyze     (FX capture + plan)",
                "POST /api/v1/compiler/optimize    (full pipeline job)",
                "GET  /api/v1/compiler/jobs/{id}   (job status & result)",
                "GET  /api/research/atlas          (filtered records)",
                "POST /api/impact/simulate         (Amdahl / capacity)",
            ],
        },
    },
    {
        "kind": "shot_left", "badge": "DASHBOARD: /", "color": VIOLET,
        "title": "Web Dashboard — Command Center (Overview)",
        "subtitle": "Start server with `python -m fable.cli serve` and open http://127.0.0.1:8000",
        "duration": 8,
        "shot": "01-overview.png",
        "caption": "Real UI Capture: Command Center (/) showing 14 stored records, CPU execution badge, and baseline exclusions",
        "side_title": "What Command Center Shows", "accent": VIOLET,
        "side_lines": [
            "• Active execution mode badge (cpu or cuda) from the backend host — never the browser GPU.",
            "• Total persisted runs (14), recent results, and flagged baseline-suspect exclusions.",
            "• Explicit capability summary: what is implemented vs unavailable on the current host.",
            "• Quick links into Compiler Studio, Hardware, Atlas, and Impact Explorer.",
        ],
    },
    {
        "kind": "two_shots", "badge": "BUILD & PROBE", "color": CYAN,
        "title": "Hardware & Environment (/hardware) + Compiler Studio (/compiler)",
        "subtitle": "Inspect probed hardware and submit PyTorch templates or code for FX capture & fusion planning",
        "duration": 9,
        "shot1": "02-hardware.png", "cap1": "Hardware & Environment (/hardware): probed CPU, software stack, unguessed GPU fields",
        "shot2": "09-compiler.png", "cap2": "Compiler Studio (/compiler): select template, dimensions, dtype, Analyze or Optimize",
        "bottom_title": "How Users Run Models in Compiler Studio", "accent": CYAN,
        "bottom_lines": [
            "1. Check /hardware to confirm device selection (auto / cuda:0 / cpu).   2. Pick a template (e.g. gelu_mlp) or paste Python code in /compiler.",
            "3. Click Analyze to inspect FX operators & fusion plan, or Optimize to compile, verify allclose, and benchmark on CUDA.",
        ],
    },
    {
        "kind": "two_shots", "badge": "RESEARCH INTEL", "color": AMBER,
        "title": "Why It Won or Lost (/why) & Experiment Atlas (/atlas)",
        "subtitle": "Signature diagnostic service: inspect evidence tiers, missing counter-tests, and flagged baselines",
        "duration": 9,
        "shot1": "03-why-experiment-12.png", "cap1": "Why It Won or Lost (/why?experiment=12): 0.99x labeled parity, cause groups & counter-tests",
        "shot2": "04-atlas.png", "cap2": "Experiment Atlas (/atlas): filter all 14 records, inspect baseline_suspect flags",
        "bottom_title": "How to Interpret Results Honestly", "accent": AMBER,
        "bottom_lines": [
            "• Experiment 12 (8x2048x2048x1024, block_pipeline) achieved 0.991x — labeled PARITY, not a speedup.",
            "• Causes are separated into verified / inferred / suspected / unknown; 3 anomalous baselines (#7, #8, #11) are excluded by default.",
        ],
    },
    {
        "kind": "two_shots", "badge": "FAILURES & PREDICT", "color": ROSE,
        "title": "Failure Library (/failures) & Prediction Lab (/predictions)",
        "subtitle": "Track declined runs, evidence gaps, and pre-run predictions without fabricating accuracy",
        "duration": 8,
        "shot1": "05-failures.png", "cap1": "Failure Library (/failures): categorized failure modes & missing evidence diagnostics",
        "shot2": "06-predictions.png", "cap2": "Prediction Lab (/predictions): accuracy marked unavailable when evaluated sample size is 0",
        "bottom_title": "Why Failure Library & Prediction Lab Matter", "accent": ROSE,
        "bottom_lines": [
            "• Failure Library surfaces unsupported ops, memory rejections, and evidence gaps instead of burying failed runs.",
            "• Prediction Lab evaluates pre-run expectations post-hoc and withholds accuracy metrics until real evaluated pairs exist.",
        ],
    },
    {
        "kind": "two_shots", "badge": "IMPACT & HISTORY", "color": EMERALD,
        "title": "Impact Explorer (/impact) & Optimization History (/history)",
        "subtitle": "Model workload capacity & Amdahl impact from verified experiments and browse persisted runs",
        "duration": 8,
        "shot1": "07-impact.png", "cap1": "Impact Explorer (/impact): refuses flagged baseline #11; marks 0.9804x as regression",
        "shot2": "08-history.png", "cap2": "Optimization History (/history): persisted runs with execution mode, strategy & status",
        "bottom_title": "Impact Simulation & Persistence Guarantees", "accent": EMERALD,
        "bottom_lines": [
            "• Impact Explorer distinguishes calculated values from projected assumptions and blocks anomalous records (#11).",
            "• Every run in History maps cleanly across Dashboard, REST API, SQLite store, and exported archive JSON.",
        ],
    },
    {
        "kind": "two_col", "badge": "RESULTS & LIMITS", "color": AMBER,
        "title": "Stored Benchmark Summary & Honest Scope Boundaries",
        "subtitle": "Recorded on NVIDIA GeForce RTX 2050 (sm_86, torch 2.9.1+cu128, Triton 3.9.0)",
        "duration": 8,
        "left": {
            "title": "Measured Results (9 Eligible Optimize Runs)", "accent": EMERALD,
            "lines": [
                "• Eligible optimize runs: n = 9 (all pass allclose numerical check).",
                "• Ratio range: 0.120x to 0.991x  |  Median: 0.925x.",
                "• Near-parity: Exp 12 (0.991x, block_pipeline) and Exp 14 (0.980x).",
                "• Single-kernel at small batch (M=8): 0.31x (launches only 4 programs on 16 SMs).",
                "• 3 records (#7, #8, #11) had 11.8x–11.9x anomalous baselines and are excluded.",
            ],
        },
        "right": {
            "title": "Explicitly Outside Scope / Limits", "accent": ROSE,
            "lines": [
                "• No LLM kernel synthesis, SFT, or GRPO training in FABLE 3.0.0.",
                "• Attention and KV-cache patterns are analysed only, not lowered.",
                "• AMD ROCm, Intel XPU, and Apple Metal are unsupported (no backend).",
                "• CPU-only hosts run analysis, history, atlas, and export/import (not Triton execution).",
                "• Legacy runs predate model-source capture and report insufficient_evidence on reproduce.",
            ],
        },
    },
    {
        "kind": "two_col", "badge": "QUICK REFERENCE", "color": CYAN,
        "title": "Ready to Use FABLE — Local Guides & Recording Scripts",
        "subtitle": "Everything is organized inside D:\\02_Coding_and_Projects\\AI_and_Machine_Learning\\Projects_Collection\\fable",
        "duration": 7,
        "left": {
            "title": "Start Using FABLE Now", "accent": CYAN, "mono": True,
            "lines": [
                "1. .venv\\Scripts\\activate",
                "2. python -m fable.cli doctor",
                "3. python -m fable.cli serve --port 8000",
                "4. Open http://127.0.0.1:8000",
                "5. Open http://127.0.0.1:8000/api/docs",
            ],
        },
        "right": {
            "title": "Documentation & Demo Kit Paths", "accent": AMBER,
            "lines": [
                "• docs/SERVICES_AND_USAGE_GUIDE.md — full service & CLI/SDK/API manual",
                "• VIDEO_RECORDING_SCRIPT.md — 7-min live demo teleprompter script",
                "• scripts/start_screen_record.ps1 — 1080p Windows screen recorder",
                "• Capstone_Submission/ — all final reports, papers, code & videos",
            ],
        },
    },
]


def find_ffmpeg() -> str:
    for c in FFMPEG_CANDIDATES:
        if c and os.path.exists(c):
            return c
    raise FileNotFoundError("ffmpeg.exe not found")


def main() -> int:
    out_path = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_OUT
    out_path.parent.mkdir(parents=True, exist_ok=True)
    ffmpeg = find_ffmpeg()
    total = len(SLIDES)
    cmd = [
        ffmpeg, "-y", "-loglevel", "error",
        "-f", "rawvideo", "-vcodec", "rawvideo",
        "-s", f"{W}x{H}", "-pix_fmt", "rgb24", "-r", str(FPS), "-i", "-",
        "-an", "-c:v", "libx264", "-preset", "veryfast",
        "-pix_fmt", "yuv420p", "-crf", "20", str(out_path),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    assert proc.stdin is not None
    total_frames = 0
    for idx, spec in enumerate(SLIDES, start=1):
        img = render_slide(idx, total, spec)
        raw = img.tobytes()
        nframes = spec["duration"] * FPS
        for _ in range(nframes):
            proc.stdin.write(raw)
        total_frames += nframes
    proc.stdin.close()
    rc = proc.wait()
    if rc != 0:
        print(f"ffmpeg failed with exit code {rc}", file=sys.stderr)
        return rc
    print(f"Rendered {out_path} ({total} slides, {total_frames} frames, {sum(s['duration'] for s in SLIDES)}s, {out_path.stat().st_size} B)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
