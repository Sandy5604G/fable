"""Record a complete live interactive FABLE 3.0.0 walkthrough with neural voice-over.

Runs the real FastAPI + React dashboard server, executes real Triton kernels on
the RTX 2050 GPU, drives Chrome at 1920x1080 via Playwright across every service
and Swagger endpoint, combines with real captured CLI/SDK runs, synthesizes
synchronized voice-over via edge-tts, and muxes to a single 1080p MP4 + SRT.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import shutil
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

from playwright.sync_api import Page, sync_playwright

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from _demo_terminal_template import build_code_explorer_html, build_terminal_html  # noqa: E402

VENV_PY = str(ROOT / ".venv" / "Scripts" / "python.exe")
CHROME_EXE = r"C:\Program Files\Google\Chrome\Application\chrome.exe"
FFMPEG_BIN = r"D:\05_Software_Installers_and_Tools\Dev_Tools\ffmpeg-9.0.1-essentials_build\ffmpeg-9.0.1-essentials_build\bin"
FFMPEG = os.path.join(FFMPEG_BIN, "ffmpeg.exe")
FFPROBE = os.path.join(FFMPEG_BIN, "ffprobe.exe")

BASE_URL = "http://127.0.0.1:8000"
WORK_DIR = ROOT / "outputs" / "videos" / "_live_work"
AUDIO_DIR = WORK_DIR / "audio"
RAW_VID_DIR = WORK_DIR / "raw_video"
SYNC_DIR = WORK_DIR / "synced"
OUT_MP4 = ROOT / "outputs" / "videos" / "FABLE_Complete_Live_Services_Demo.mp4"
OUT_SRT = ROOT / "outputs" / "videos" / "FABLE_Complete_Live_Services_Demo.srt"
SUBMISSION_DIR = ROOT / "Capstone_Submission" / "05_Demo_Video_and_User_Guide"
CLI_JSON = ROOT / "outputs" / "videos" / "cli_sdk_recordings.json"

VOICE = "en-US-AndrewNeural"
VOICE_RATE = "+5%"


SCENES: list[dict[str, str]] = [
    {
        "id": "01_architecture",
        "title": "Architecture & Modular Codebase",
        "narration": (
            "Welcome to the complete live walkthrough of FABLE version 3.0.0, Fast Autonomous Block-Level Execution. "
            "FABLE is a measurement-gated PyTorch-to-Triton kernel analysis, fusion, autotuning, benchmarking, and explanation toolkit. "
            "In Visual Studio Code, notice how the codebase is cleanly structured around one core engine in fable slash engine dot py, "
            "exposed through three thin interfaces: the command-line interface in cli dot py, the Python SDK in sdk dot py, and the FastAPI plus React dashboard in api and frontend. "
            "Every service — runtime hardware probing, FX and AST graph capture, pattern detection, Triton kernel emission, numerical verification, explanation, prediction tracking, impact simulation, and reproducibility — reads and writes the same SQLite store."
        ),
    },
    {
        "id": "02_command_center",
        "title": "Command Center & Governing Rule",
        "narration": (
            "Here is the live React dashboard served by FastAPI on port 8000. "
            "On the Command Center overview, the top status badges report live hardware truth from the backend machine: Triton execution is available, and the active device is cuda zero. "
            "FABLE follows one strict governing rule: report only what is true on the machine running the request. "
            "It never hardcodes GPU names, never hides regressions, and enforces numerical verification before accepting any timing. "
            "From this screen you can jump directly into Compiler Studio, Kernel Lab, Autotuning Center, Benchmark Center, and all five research intelligence modules."
        ),
    },
    {
        "id": "03_cli_diagnostics",
        "title": "CLI Diagnostics & Hardware Intelligence",
        "narration": (
            "Let us begin in the terminal with FABLE's Hardware Intelligence and Diagnostics service. "
            "Running python dash m fable dot cli doctor inspects Python 3.14, PyTorch 2.9.1 with CUDA 12.8, NVIDIA driver 610.91, the GeForce RTX 2050 with 16 streaming multiprocessors, Triton 3.9.0, SQLite integrity, and the built React frontend. "
            "It sets the explicit mode to cuda execution. On a CPU-only laptop, doctor switches cleanly to history only mode so analysis and research tools remain usable without inventing GPU numbers. "
            "Next, fable info prints the probed hardware table, and fable templates lists all seven built-in PyTorch reference workloads."
        ),
    },
    {
        "id": "04_hardware_monitor",
        "title": "Hardware & Environment + Runtime Monitor",
        "narration": (
            "Back in the live web dashboard under Observe, we open Hardware and Environment. "
            "Clicking Re-probe refreshes live runtime values directly from PyTorch and CUDA, showing compute capability, shared memory, precision support across float32, float16, and bfloat16, and device selection overrides. "
            "Below, the Workload Compatibility Preview checks memory feasibility without executing kernels. Setting M to 128 and clicking Preview Plan confirms triton cuda is feasible and estimates required bytes against free VRAM. "
            "Switching to Runtime Monitor shows live 2.5-second polling of device memory, PyTorch cache reservations, and live allocations."
        ),
    },
    {
        "id": "05_capture_compiler_fusion",
        "title": "Model Capture, Compiler Studio & Fusion Explorer",
        "narration": (
            "Now let us demonstrate the Model Capture, Pattern Matching, and Execution Planner services. "
            "In the CLI, fable analyze traces gelu mlp with torch dot fx and ShapeProp, detects the linear, GELU, linear pattern, removes 128 megabytes of intermediate memory traffic, and cuts launches from 3 to 1. "
            "By contrast, analyzing normed residual reports block fusion executable False — refusing full-graph lowering because surrounding ops are outside the fused block. "
            "In Compiler Studio on the dashboard, we select gelu mlp and click Analyze to inspect the original FX graph against the lowered plan. "
            "Switching to Paste Source runs zero-execution Python AST analysis statically. "
            "Back on the template tab, clicking Optimize compiles, autotunes, verifies with torch dot allclose, and benchmarks the Triton kernel live on our RTX 2050, and Export Standalone Kernel generates the self-contained Python kernel file. "
            "Finally, Fusion Explorer inspects dataflow legality for swiglu mlp and lists each candidate's eligibility reasons."
        ),
    },
    {
        "id": "06_kernel_lab",
        "title": "Kernel Lab — Execute, Verify & Benchmark",
        "narration": (
            "Moving to Kernel Lab under Build, you can test individual Triton kernels directly on real GPU tensors. "
            "The right panel displays the actual generated Triton source code for fused mlp. "
            "First, clicking Execute runs the Triton kernel on cuda zero and confirms all output values are finite with median and P95 latency. "
            "Second, clicking Verify runs FABLE's strict correctness gate against eager PyTorch, reporting max absolute error, RMSE, cosine similarity, and allclose pass status. "
            "Third, clicking Benchmark times both PyTorch and Triton in the same CUDA-event harness and plots the per-repetition latency sample distribution."
        ),
    },
    {
        "id": "07_autotuning",
        "title": "Autotuning Center & Fingerprinted Cache",
        "narration": (
            "Next is the Autotuning Center. FABLE supports deterministic grid search, random sampling, Bayesian Gaussian-process optimization, evolutionary search, and experimental GRPO policy search. "
            "We select the matmul gelu kernel, choose Bayesian optimization with 6 candidates, and click Run Autotune. "
            "Notice that FABLE prunes tile configurations of BLOCK M, BLOCK N, BLOCK K, warps, and stages against the GPU's probed shared-memory budget before compiling. "
            "Every valid trial is compiled, verified, and timed live, producing the best configuration, convergence plot, and a cache entry fingerprinted by shape, dtype, and hardware."
        ),
    },
    {
        "id": "08_measure_services",
        "title": "Benchmark Center, M/K/N Profiler & Memory Roofline",
        "narration": (
            "Under the Measure group, Benchmark Center lets you run side-by-side comparisons and inspect the 25-plus persisted experiment snapshots in SQLite. "
            "Next, the M K N Profiler sweeps tensor dimensions to reveal exactly where fusion helps or regresses. "
            "Configuring a sweep over M equals 8 and 128 for matmul gelu and clicking Run Sweep verifies and times every point against PyTorch, keeping failed points visible rather than hiding them. "
            "Then Memory and Roofline computes analytical global-memory bytes saved from the captured graph and plots the RTX 2050 roofline curve, showing compute ceiling versus memory bandwidth slope."
        ),
    },
    {
        "id": "09_analyze_chat_inference",
        "title": "Terminal Chatbot & Local Model Runtime",
        "narration": (
            "In the Analyze section, Terminal Chatbot provides a deterministic, rule-based assistant grounded directly in the live GPU probe, autotune cache, and SQLite database — never a hallucinating language model. "
            "Clicking a starter prompt like why a fused MLP is slower than PyTorch, or asking which kernels are implemented, returns exact evidence from stored experiments, with an expandable metadata badge confirming the deterministic-rules engine. "
            "Alongside it, Model Runtime exposes optional local Qwen 2.5 0.5B and vLLM serving controls, transparently reporting transformers availability and VRAM readiness."
        ),
    },
    {
        "id": "10_research_history_atlas_why",
        "title": "History, Experiment Atlas & Why It Won or Lost",
        "narration": (
            "Now we enter FABLE's signature Research Intelligence suite. "
            "Optimization History lists every persisted run in SQLite so you can expand full configuration and environment payloads. "
            "Experiment Atlas lets you filter stored experiments by dimensions, strategy, correctness, and baseline quality. Applying the clean quality filter highlights valid runs while explicitly labelling the three baseline-suspect anomalies, experiments 7, 8, and 11, which are excluded from aggregate statistics. "
            "Opening Experiment 12 in Why It Won or Lost displays the full causal breakdown: a 0.991x ratio classified honestly as parity, causes grouped into verified, inferred, suspected, and unknown tiers, and explicit counter-tests not yet executed."
        ),
    },
    {
        "id": "11_failures_predictions",
        "title": "Failure Library & Prediction Lab",
        "narration": (
            "Failure Library preserves every regression, failed check, and data-quality gap instead of discarding negative results. "
            "Experiments are grouped across ten evidence-backed failure categories such as candidate slower and baseline anomaly, with direct links back to their explanation records. "
            "Next, Prediction Lab enforces strict temporal hygiene: predictions must be sealed before execution to count as pre-run, while post-hoc or timing-unverified records are excluded. When sample counts are too small, directional accuracy honestly reports unavailable rather than making weak statistical claims."
        ),
    },
    {
        "id": "12_impact_explorer",
        "title": "Impact Explorer & Evidence Tagging",
        "narration": (
            "Impact Explorer models downstream workload, Amdahl, capacity, deployment, and trade-off effects exclusively from clean, verified experiments — explicitly refusing flagged baselines like experiment 11. "
            "Selecting Experiment 12, we run Workload Simulation and add it to our session report, then enter an explicit optimized fraction of 0.4 in the Amdahl tab, compute Capacity and Trade-offs, and assemble the structured Impact Report. "
            "Every metric carries an explicit evidence tag — measured, calculated, estimated, or hypothetical — and exports cleanly as JSON, CSV, or Markdown."
        ),
    },
    {
        "id": "13_repro_settings_about",
        "title": "Reproducibility Service, Settings & Scope Limits",
        "narration": (
            "FABLE's Reproducibility service lets you inspect, export, and verify experiments across machines from the command line. "
            "Running fable explain 12 prints the parity verdict and causal counts. Fable export packages the store into a SHA-256 checksummed zip archive, and fable import dry-run checks for duplicates without overwriting local records. "
            "Running fable reproduce 12 compare-only inspects whether enough source and hardware evidence exists for controlled cross-machine verification. "
            "Back in the dashboard, Settings and About and Limits document the configuration and exact scope boundaries of FABLE 3.0.0."
        ),
    },
    {
        "id": "14_swagger_sdk_wrap",
        "title": "FastAPI Swagger REST API & Python SDK",
        "narration": (
            "Finally, everything we used in the dashboard and CLI is available over HTTP and in Python code. "
            "Opening FastAPI Swagger documentation at slash api slash docs, we expand GET system hardware, click Try it out and Execute to retrieve the live JSON hardware snapshot, and execute GET system plan to preview workload feasibility directly from Swagger. "
            "In Python, importing fable lets you call fable dot analyze and fable dot optimize on any traceable PyTorch module — here achieving a verified 1.48x measured speedup on our RTX 2050 for shape 4 by 128 by 1024, while smaller shapes honestly report launch-overhead regressions. "
            "That concludes our complete, end-to-end live walkthrough of every FABLE 3.0.0 service. Thank you for watching."
        ),
    },
]


def ffprobe_duration(path: Path) -> float:
    res = subprocess.run(
        [FFPROBE, "-v", "error", "-show_entries", "format=duration", "-of", "default=noprint_wrappers=1:nokey=1", str(path)],
        capture_output=True, text=True, check=True,
    )
    return float(res.stdout.strip())


async def _synth_one(text: str, out_mp3: Path) -> None:
    import edge_tts
    comm = edge_tts.Communicate(text, VOICE, rate=VOICE_RATE)
    await comm.save(str(out_mp3))


def generate_all_audio(skip_existing: bool = False) -> dict[str, float]:
    AUDIO_DIR.mkdir(parents=True, exist_ok=True)
    durations: dict[str, float] = {}
    for sc in SCENES:
        mp3 = AUDIO_DIR / f"{sc['id']}.mp3"
        if not (skip_existing and mp3.exists() and mp3.stat().st_size > 1000):
            print(f"[TTS] Synthesizing {sc['id']}...")
            asyncio.run(_synth_one(sc["narration"], mp3))
        dur = ffprobe_duration(mp3)
        durations[sc["id"]] = dur
        print(f"[TTS] {sc['id']}: {dur:.2f}s")
    return durations


def ensure_server() -> subprocess.Popen | None:
    try:
        with urllib.request.urlopen(f"{BASE_URL}/api/health", timeout=2) as r:
            if r.status == 200:
                print("[SERVER] FABLE server already running on port 8000.")
                return None
    except Exception:
        pass
    print("[SERVER] Starting FABLE server on http://127.0.0.1:8000 ...")
    proc = subprocess.Popen(
        [VENV_PY, "-m", "fable.cli", "serve", "--host", "127.0.0.1", "--port", "8000"],
        cwd=str(ROOT),
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    for _ in range(60):
        try:
            with urllib.request.urlopen(f"{BASE_URL}/api/health", timeout=2) as r:
                if r.status == 200:
                    print("[SERVER] Health check OK!")
                    return proc
        except Exception:
            time.sleep(0.5)
    proc.terminate()
    raise RuntimeError("FABLE server failed to start within 30s")


def wait_until(t0: float, target_s: float) -> None:
    rem = target_s - (time.monotonic() - t0)
    if rem > 0:
        time.sleep(rem)


def smooth_scroll(page: Page, delta_y: int, steps: int = 8, delay: float = 0.08) -> None:
    step = delta_y / max(1, steps)
    for _ in range(steps):
        page.mouse.wheel(0, step)
        time.sleep(delay)


def stream_terminal_block(page: Page, section: str, command: str, output: str, budget_s: float) -> None:
    page.evaluate("s => window.addSection(s)", section)
    page.evaluate("c => window.startCmd(c)", command)
    lines = output.splitlines()
    if not lines:
        return
    per_line = min(0.16, max(0.03, (budget_s * 0.72) / max(1, len(lines))))
    for ln in lines:
        page.evaluate("l => window.appendLine(l)", ln)
        time.sleep(per_line)


def record_scene(browser, scene_id: str, audio_dur: float, fn) -> Path:
    RAW_VID_DIR.mkdir(parents=True, exist_ok=True)
    ctx_dir = RAW_VID_DIR / scene_id
    if ctx_dir.exists():
        shutil.rmtree(ctx_dir)
    ctx_dir.mkdir(parents=True, exist_ok=True)

    ctx = browser.new_context(
        viewport={"width": 1920, "height": 1080},
        record_video_dir=str(ctx_dir),
        record_video_size={"width": 1920, "height": 1080},
        device_scale_factor=1,
    )
    page = ctx.new_page()
    page.set_default_timeout(45000)
    t0 = time.monotonic()
    try:
        fn(page, t0, audio_dur)
        wait_until(t0, audio_dur + 0.8)
    finally:
        vid_path = page.video.path() if page.video else None
        ctx.close()
    if not vid_path or not os.path.exists(vid_path):
        webms = list(ctx_dir.glob("*.webm"))
        if not webms:
            raise RuntimeError(f"No recorded video for {scene_id}")
        return webms[0]
    return Path(vid_path)


def sync_scene(scene_id: str, raw_webm: Path, mp3: Path, audio_dur: float) -> tuple[Path, float]:
    SYNC_DIR.mkdir(parents=True, exist_ok=True)
    out_mp4 = SYNC_DIR / f"{scene_id}.mp4"
    vid_dur = ffprobe_duration(raw_webm)
    target_dur = max(vid_dur, audio_dur + 0.6)
    # Transcode video to 30fps CFR H.264 and pad audio cleanly to exact target_dur
    cmd = [
        FFMPEG, "-y",
        "-i", str(raw_webm),
        "-i", str(mp3),
        "-filter_complex", f"[0:v]fps=30,scale=1920:1080,format=yuv420p[v];[1:a]apad=whole_dur={target_dur:.3f}[a]",
        "-map", "[v]", "-map", "[a]",
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "20",
        "-c:a", "aac", "-b:a", "192k", "-ar", "44100", "-ac", "2",
        "-t", f"{target_dur:.3f}",
        str(out_mp4),
    ]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    actual_dur = ffprobe_duration(out_mp4)
    print(f"[SYNC] {scene_id}: audio={audio_dur:.2f}s raw_vid={vid_dur:.2f}s -> synced={actual_dur:.2f}s")
    return out_mp4, actual_dur


# ---------------------------------------------------------------------------
# Scene implementations
# ---------------------------------------------------------------------------

def make_scene_fns(cli_data: dict) -> dict[str, callable]:
    code_html = WORK_DIR / "code_explorer.html"
    term_html = WORK_DIR / "term_player.html"

    def read_snippet(rel: str, n_lines: int = 120) -> str:
        lines = (ROOT / rel).read_text(encoding="utf-8", errors="replace").splitlines()
        return "\n".join(lines[:n_lines])

    files = [
        {"name": "fable/engine.py", "short": "engine.py", "subtitle": "Core Pipeline: Capture -> Plan -> Compile -> Verify -> Benchmark", "code": read_snippet("fable/engine.py", 120)},
        {"name": "fable/cli.py", "short": "cli.py", "subtitle": "14 CLI Commands sharing the Core Engine", "code": read_snippet("fable/cli.py", 120)},
        {"name": "fable/sdk.py", "short": "sdk.py", "subtitle": "Public Python SDK: fable.analyze & fable.optimize", "code": read_snippet("fable/sdk.py", 120)},
        {"name": "fable/compiler/patterns.py", "short": "patterns.py", "subtitle": "Conservative Pattern Matcher (8 lowered + 2 analysed-only)", "code": read_snippet("fable/compiler/patterns.py", 120)},
        {"name": "fable/api/app.py", "short": "app.py", "subtitle": "FastAPI REST Server + React 18 Dashboard Mount", "code": read_snippet("fable/api/app.py", 91)},
    ]
    code_html.write_text(build_code_explorer_html(files), encoding="utf-8")

    def scene_01(page: Page, t0: float, dur: float) -> None:
        page.goto(code_html.as_uri())
        time.sleep(6.0)
        page.evaluate("window.showFile(0, 22)")
        time.sleep(5.0)
        page.evaluate("window.showFile(1, 0)")
        time.sleep(6.0)
        page.evaluate("window.showFile(1, 35)")
        time.sleep(4.0)
        page.evaluate("window.showFile(2, 0)")
        time.sleep(6.0)
        page.evaluate("window.showFile(2, 28)")
        time.sleep(5.0)
        page.evaluate("window.showFile(3, 0)")
        time.sleep(7.0)
        page.evaluate("window.showFile(4, 0)")
        wait_until(t0, dur + 0.6)

    def scene_02(page: Page, t0: float, dur: float) -> None:
        page.goto(f"{BASE_URL}/")
        page.wait_for_selector("h1:has-text('Command Center')")
        time.sleep(3.5)
        smooth_scroll(page, 520, steps=10, delay=0.12)
        time.sleep(3.5)
        smooth_scroll(page, 450, steps=8, delay=0.12)
        time.sleep(2.5)
        smooth_scroll(page, -970, steps=8, delay=0.1)

    def scene_03(page: Page, t0: float, dur: float) -> None:
        term_html.write_text(build_terminal_html("CLI Diagnostics & Hardware", "cuda_execution mode"), encoding="utf-8")
        page.goto(term_html.as_uri())
        stream_terminal_block(page, "── [1/3] Installation & Environment Diagnostics", cli_data["doctor"]["command"], cli_data["doctor"]["output"], dur * 0.45)
        time.sleep(0.8)
        stream_terminal_block(page, "── [2/3] Runtime Hardware Probe", cli_data["info"]["command"], cli_data["info"]["output"], dur * 0.25)
        time.sleep(0.6)
        stream_terminal_block(page, "── [3/3] Built-in PyTorch Workload Templates", cli_data["templates"]["command"], cli_data["templates"]["output"], dur * 0.20)

    def scene_04(page: Page, t0: float, dur: float) -> None:
        page.goto(f"{BASE_URL}/hardware")
        page.wait_for_selector("h1:has-text('Hardware')")
        time.sleep(2.0)
        page.get_by_role("button", name="Re-probe").click()
        time.sleep(2.0)
        smooth_scroll(page, 650, steps=10, delay=0.1)
        m_input = page.get_by_label("M / batch")
        m_input.fill("128")
        time.sleep(0.5)
        page.get_by_role("button", name="Preview plan").click()
        page.wait_for_selector("text=triton_cuda", timeout=15000)
        time.sleep(3.0)
        smooth_scroll(page, 350, steps=6, delay=0.1)
        time.sleep(2.0)
        page.goto(f"{BASE_URL}/monitor")
        page.wait_for_selector("h1:has-text('Runtime Monitor')")
        time.sleep(4.5)
        smooth_scroll(page, 300, steps=6, delay=0.1)

    def scene_05(page: Page, t0: float, dur: float) -> None:
        # Part A: Terminal analyze outputs (~14s)
        term_html.write_text(build_terminal_html("Capture & Pattern Matching CLI", "torch.fx + ShapeProp"), encoding="utf-8")
        page.goto(term_html.as_uri())
        stream_terminal_block(page, "── [1/2] Full-Block Fusion (gelu_mlp)", cli_data["analyze_gelu"]["command"], cli_data["analyze_gelu"]["output"], 6.0)
        time.sleep(0.5)
        stream_terminal_block(page, "── [2/2] Conservative Partial Guard (normed_residual)", cli_data["analyze_normed"]["command"], cli_data["analyze_normed"]["output"], 6.0)
        time.sleep(1.0)

        # Part B: Compiler Studio live UI
        page.goto(f"{BASE_URL}/compiler")
        page.wait_for_selector("h1:has-text('Compiler Studio')")
        time.sleep(1.0)
        page.get_by_role("button", name="Analyze").click()
        page.wait_for_selector("text=Analysis summary", timeout=20000)
        time.sleep(2.0)
        smooth_scroll(page, 480, steps=8, delay=0.08)
        time.sleep(1.5)
        smooth_scroll(page, -480, steps=6, delay=0.08)

        # Switch to AST tab and analyze statically
        page.get_by_role("button", name="Paste source (AST)").click()
        time.sleep(0.8)
        page.get_by_role("button", name="Analyze").click()
        page.wait_for_selector("text=Analysis summary", timeout=15000)
        time.sleep(2.0)

        # Back to template and Optimize live on RTX 2050
        page.get_by_role("button", name="Built-in template").click()
        time.sleep(0.5)
        page.get_by_label("Batch (M)").fill("4")
        time.sleep(0.4)
        page.get_by_role("button", name="Optimize").click()
        page.wait_for_selector("text=Final correctness", timeout=60000)
        time.sleep(2.0)
        smooth_scroll(page, 620, steps=8, delay=0.1)
        export_btn = page.get_by_role("button", name="Export standalone kernel")
        if export_btn.count() > 0:
            export_btn.click()
            page.wait_for_selector("text=Exported", timeout=20000)
            time.sleep(2.0)

        # Part C: Fusion Explorer
        page.goto(f"{BASE_URL}/fusion")
        page.wait_for_selector("h1:has-text('Fusion Explorer')")
        page.get_by_label("Template").select_option("swiglu_mlp")
        page.get_by_role("button", name="Detect patterns").click()
        page.wait_for_selector("text=swiglu_mlp", timeout=20000)
        time.sleep(2.5)

    def scene_06(page: Page, t0: float, dur: float) -> None:
        page.goto(f"{BASE_URL}/lab")
        page.wait_for_selector("h1:has-text('Kernel Lab')")
        time.sleep(1.5)
        smooth_scroll(page, 700, steps=10, delay=0.1)
        time.sleep(1.8)
        smooth_scroll(page, -700, steps=8, delay=0.08)

        page.get_by_role("button", name="Execute").click()
        page.wait_for_selector("text=all finite", timeout=45000)
        time.sleep(2.0)

        page.get_by_role("button", name="Verify").click()
        page.wait_for_selector("text=Cosine similarity", timeout=45000)
        time.sleep(2.0)

        page.get_by_role("button", name="Benchmark").click()
        page.wait_for_selector("text=PyTorch median", timeout=45000)
        smooth_scroll(page, 500, steps=8, delay=0.1)
        time.sleep(2.5)

    def scene_07(page: Page, t0: float, dur: float) -> None:
        page.goto(f"{BASE_URL}/autotune")
        page.wait_for_selector("h1:has-text('Autotuning Center')")
        page.get_by_label("Kernel").select_option("matmul_gelu")
        page.get_by_label("Strategy").select_option("bayes")
        page.get_by_label("Max candidates").fill("6")
        time.sleep(1.0)
        page.get_by_role("button", name="Run autotune").click()
        page.wait_for_selector("text=Best configuration", timeout=60000)
        time.sleep(2.5)
        smooth_scroll(page, 500, steps=8, delay=0.1)
        time.sleep(3.0)

    def scene_08(page: Page, t0: float, dur: float) -> None:
        page.goto(f"{BASE_URL}/benchmarks")
        page.wait_for_selector("h1:has-text('Benchmark Center')")
        page.locator("label:has(span:text-is('Kernel')) select").select_option("matmul_gelu")
        page.locator("label:has(span:text-is('M')) input").fill("256")
        page.get_by_role("button", name="Run benchmark").click()
        page.wait_for_selector("text=FABLE median", timeout=45000)
        time.sleep(2.5)
        smooth_scroll(page, 400, steps=6, delay=0.1)
        time.sleep(1.5)

        page.goto(f"{BASE_URL}/profiler")
        page.wait_for_selector("h1:has-text('M/K/N Profiler')")
        page.locator("label:has(span:text-is('Kernel')) select").select_option("matmul_gelu")
        for m_val in ["M=1", "M=32", "M=512"]:
            btn = page.get_by_role("button", name=m_val, exact=True)
            if btn.count() > 0:
                btn.click()
        page.locator("label:has(span:text-is('K steps')) input").fill("2")
        page.locator("label:has(span:text-is('N steps')) input").fill("2")
        page.locator("label:has(span:text-is('Reps / point')) input").fill("5")
        page.get_by_role("button", name="Run sweep").click()
        page.wait_for_selector("text=M sweep", timeout=60000)
        time.sleep(2.5)
        smooth_scroll(page, 420, steps=6, delay=0.1)
        time.sleep(1.5)

        page.goto(f"{BASE_URL}/memory")
        page.wait_for_selector("h1:has-text('Memory & Roofline')")
        page.get_by_role("button", name="Analyze memory").click()
        time.sleep(2.5)
        smooth_scroll(page, 480, steps=8, delay=0.1)

    def scene_09(page: Page, t0: float, dur: float) -> None:
        page.goto(f"{BASE_URL}/chat")
        page.wait_for_selector("h1:has-text('Terminal Chatbot')")
        time.sleep(1.5)
        page.get_by_role("button", name="Why is my fused MLP slower than PyTorch?").click()
        time.sleep(2.5)
        inp = page.locator("input[placeholder*='Ask']")
        if inp.count() == 0:
            inp = page.locator("form input")
        inp.fill("What kernels are implemented?")
        inp.press("Enter")
        time.sleep(3.0)

        page.goto(f"{BASE_URL}/inference")
        page.wait_for_selector("h1:has-text('Model Runtime')")
        time.sleep(2.5)
        smooth_scroll(page, 450, steps=8, delay=0.1)

    def scene_10(page: Page, t0: float, dur: float) -> None:
        page.goto(f"{BASE_URL}/history")
        page.wait_for_selector("h1:has-text('Optimization History')")
        time.sleep(2.5)
        first_row = page.locator("tbody tr").first
        if first_row.count() > 0:
            first_row.click()
            time.sleep(2.0)

        page.goto(f"{BASE_URL}/atlas")
        page.wait_for_selector("h1:has-text('Experiment Atlas')")
        time.sleep(2.0)
        page.locator("label:has(span:text-is('Quality')) select").select_option("clean")
        page.get_by_role("button", name="Apply").click()
        time.sleep(2.5)
        smooth_scroll(page, 420, steps=6, delay=0.1)
        time.sleep(1.5)

        page.goto(f"{BASE_URL}/why?experiment=12")
        page.wait_for_selector("text=Verdict", timeout=20000)
        time.sleep(3.0)
        smooth_scroll(page, 550, steps=8, delay=0.12)
        time.sleep(3.0)
        smooth_scroll(page, 550, steps=8, delay=0.12)

    def scene_11(page: Page, t0: float, dur: float) -> None:
        page.goto(f"{BASE_URL}/failures")
        page.wait_for_selector("h1:has-text('Failure Library')")
        time.sleep(3.0)
        smooth_scroll(page, 520, steps=8, delay=0.12)
        time.sleep(2.5)

        page.goto(f"{BASE_URL}/predictions")
        page.wait_for_selector("h1:has-text('Prediction Lab')")
        time.sleep(3.5)
        smooth_scroll(page, 520, steps=8, delay=0.12)

    def scene_12(page: Page, t0: float, dur: float) -> None:
        page.goto(f"{BASE_URL}/impact")
        page.wait_for_selector("h1:has-text('Impact Explorer')")
        page.wait_for_selector("text=Measured source", timeout=15000)
        exp_sel = page.locator("label:has(span:text-is('Experiment')) select")
        opts = exp_sel.locator("option").all_text_contents()
        for idx, txt in enumerate(opts):
            if txt.startswith("#12 "):
                val = exp_sel.locator("option").nth(idx).get_attribute("value")
                if val:
                    exp_sel.select_option(val)
                break
        time.sleep(1.0)
        page.get_by_role("button", name="Calculate").click()
        page.wait_for_selector("button:has-text('Add to report')", timeout=15000)
        page.get_by_role("button", name="Add to report").click()
        time.sleep(1.5)

        page.get_by_role("button", name="Amdahl").click()
        page.locator("label:has(span:text-is('Optimized fraction (required)')) input").fill("0.4")
        page.get_by_role("button", name="Calculate").click()
        page.wait_for_selector("button:has-text('Add to report')", timeout=15000)
        page.get_by_role("button", name="Add to report").click()
        time.sleep(1.5)

        page.get_by_role("button", name="Trade-offs", exact=True).click()
        page.get_by_role("button", name="Calculate", exact=True).click()
        page.wait_for_selector("button:has-text('Add to report')", timeout=15000)
        page.get_by_role("button", name="Add to report", exact=True).click()
        time.sleep(1.2)

        page.get_by_role("button", name="Report", exact=True).click()
        page.get_by_role("button", name="Build report", exact=True).click()
        page.wait_for_selector("pre", timeout=15000)
        smooth_scroll(page, 450, steps=8, delay=0.1)

    def scene_13(page: Page, t0: float, dur: float) -> None:
        term_html.write_text(build_terminal_html("Reproducibility & Archive CLI", "SHA-256 Manifest"), encoding="utf-8")
        page.goto(term_html.as_uri())
        stream_terminal_block(page, "── [1/4] Experiment Explanation", cli_data["explain_12"]["command"], cli_data["explain_12"]["output"], 4.5)
        stream_terminal_block(page, "── [2/4] Checksummed Archive Export", cli_data["export_zip"]["command"], cli_data["export_zip"]["output"], 3.5)
        stream_terminal_block(page, "── [3/4] Safe Duplicate-Guarded Import Dry-Run", cli_data["import_dry"]["command"], cli_data["import_dry"]["output"], 3.5)
        stream_terminal_block(page, "── [4/4] Cross-Machine Reproduction Check", cli_data["reproduce_12"]["command"], cli_data["reproduce_12"]["output"], 4.5)
        time.sleep(1.5)

        page.goto(f"{BASE_URL}/settings")
        page.wait_for_selector("h1:has-text('Settings')")
        time.sleep(2.5)
        page.goto(f"{BASE_URL}/about")
        page.wait_for_selector("h1:has-text('About')")
        time.sleep(2.5)
        smooth_scroll(page, 400, steps=6, delay=0.1)

    def scene_14(page: Page, t0: float, dur: float) -> None:
        page.goto(f"{BASE_URL}/api/docs")
        page.wait_for_selector(".swagger-ui .opblock", timeout=20000)
        time.sleep(1.5)
        hw_op = page.locator(".opblock-get:has-text('/api/v1/system/hardware')").first
        hw_op.locator(".opblock-summary").click()
        time.sleep(0.8)
        hw_op.get_by_role("button", name="Try it out").click()
        time.sleep(0.5)
        hw_op.get_by_role("button", name="Execute").click()
        hw_op.locator(".responses-table .response-col_status:has-text('200')").first.wait_for(timeout=15000)
        time.sleep(2.5)

        an_op = page.locator(".opblock-get:has-text('/api/v1/system/plan')").first
        an_op.scroll_into_view_if_needed()
        an_op.locator(".opblock-summary").click()
        time.sleep(0.8)
        an_op.get_by_role("button", name="Try it out").click()
        time.sleep(0.5)
        an_op.get_by_role("button", name="Execute").click()
        an_op.locator(".responses-table .response-col_status:has-text('200')").first.wait_for(timeout=15000)
        time.sleep(2.5)

        # Switch to Python SDK live output view
        term_html.write_text(build_terminal_html("Python SDK — fable.analyze & fable.optimize", "RTX 2050 Live Execution"), encoding="utf-8")
        page.goto(term_html.as_uri())
        page.evaluate("([t, c]) => window.appendCodeBlock(t, c)", ["sdk_demo.py", cli_data["sdk_demo"]["code"]])
        time.sleep(1.0)
        stream_terminal_block(page, "── Live Python SDK Execution Output", cli_data["sdk_demo"]["command"], cli_data["sdk_demo"]["output"], 6.0)

    return {
        "01_architecture": scene_01,
        "02_command_center": scene_02,
        "03_cli_diagnostics": scene_03,
        "04_hardware_monitor": scene_04,
        "05_capture_compiler_fusion": scene_05,
        "06_kernel_lab": scene_06,
        "07_autotuning": scene_07,
        "08_measure_services": scene_08,
        "09_analyze_chat_inference": scene_09,
        "10_research_history_atlas_why": scene_10,
        "11_failures_predictions": scene_11,
        "12_impact_explorer": scene_12,
        "13_repro_settings_about": scene_13,
        "14_swagger_sdk_wrap": scene_14,
    }


def fmt_srt_time(sec: float) -> str:
    ms = int(round(sec * 1000))
    h, ms = divmod(ms, 3_600_000)
    m, ms = divmod(ms, 60_000)
    s, ms = divmod(ms, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def write_srt(synced: list[tuple[dict, Path, float]]) -> None:
    lines: list[str] = []
    cur = 0.0
    for idx, (sc, _, dur) in enumerate(synced, 1):
        lines.append(str(idx))
        lines.append(f"{fmt_srt_time(cur)} --> {fmt_srt_time(cur + dur - 0.1)}")
        lines.append(sc["narration"])
        lines.append("")
        cur += dur
    OUT_SRT.write_text("\n".join(lines), encoding="utf-8")


def concat_all(synced: list[tuple[dict, Path, float]]) -> None:
    list_file = WORK_DIR / "concat_list.txt"
    list_file.write_text(
        "\n".join(f"file '{p.as_posix()}'" for _, p, _ in synced),
        encoding="utf-8",
    )
    subprocess.run(
        [FFMPEG, "-y", "-f", "concat", "-safe", "0", "-i", str(list_file), "-c", "copy", str(OUT_MP4)],
        check=True,
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-tts", action="store_true")
    ap.add_argument("--resume", action="store_true", help="Reuse already-synced scene MP4s")
    ap.add_argument("--only-scene", type=str, default="", help="Record only matching scene id prefix")
    args = ap.parse_args()

    WORK_DIR.mkdir(parents=True, exist_ok=True)
    cli_data = json.loads(CLI_JSON.read_text(encoding="utf-8"))
    durations = generate_all_audio(skip_existing=args.skip_tts)

    server_proc = ensure_server()
    scene_fns = make_scene_fns(cli_data)
    synced_results: list[tuple[dict, Path, float]] = []

    try:
        with sync_playwright() as pw:
            browser = pw.chromium.launch(executable_path=CHROME_EXE, headless=True)
            try:
                for sc in SCENES:
                    sid = sc["id"]
                    mp4_existing = SYNC_DIR / f"{sid}.mp4"
                    if (args.resume and mp4_existing.exists() and mp4_existing.stat().st_size > 10_000) or (
                        args.only_scene and not sid.startswith(args.only_scene)
                    ):
                        if mp4_existing.exists():
                            d_ex = ffprobe_duration(mp4_existing)
                            print(f"[SKIP] Reusing {sid} ({d_ex:.2f}s)")
                            synced_results.append((sc, mp4_existing, d_ex))
                        continue
                    print(f"[REC] Recording {sid} (audio={durations[sid]:.2f}s)...")
                    raw_webm = record_scene(browser, sid, durations[sid], scene_fns[sid])
                    mp4, actual_dur = sync_scene(sid, raw_webm, AUDIO_DIR / f"{sid}.mp3", durations[sid])
                    synced_results.append((sc, mp4, actual_dur))
            finally:
                browser.close()
    finally:
        if server_proc is not None:
            server_proc.terminate()
            server_proc.wait(timeout=10)

    if len(synced_results) == len(SCENES):
        print("[MUX] Concatenating all 14 scenes...")
        concat_all(synced_results)
        write_srt(synced_results)
        SUBMISSION_DIR.mkdir(parents=True, exist_ok=True)
        shutil.copy2(OUT_MP4, SUBMISSION_DIR / OUT_MP4.name)
        shutil.copy2(OUT_SRT, SUBMISSION_DIR / OUT_SRT.name)
        total_dur = ffprobe_duration(OUT_MP4)
        print(f"[DONE] {OUT_MP4} ({total_dur:.1f}s, {OUT_MP4.stat().st_size / (1024*1024):.2f} MB)")
        print(f"[DONE] Copied to {SUBMISSION_DIR}")


if __name__ == "__main__":
    main()
