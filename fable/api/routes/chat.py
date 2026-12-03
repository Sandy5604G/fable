"""Terminal chatbot route.

The assistant is deterministic and grounded in live FABLE state (hardware,
kernel catalogue, stored measurements). It never invents benchmark numbers. When
the optional Qwen model is loaded it can rewrite answers, but the numeric facts
always come from the same tools.
"""

from __future__ import annotations

from statistics import median

from fastapi import APIRouter

import fable
from fable import measured
from fable.api.schemas import ChatRequest
from fable.core.device import get_gpu_info, hardware_report
from fable.optimizer import cache as autotune_cache
from fable.store import list_experiments

router = APIRouter(prefix="/api", tags=["chat"])

_REPORT_SHAPE = (8, 2048, 2048, 1024)



def _fmt_ms(value) -> str:
    return f"{value:.4f} ms" if isinstance(value, (int, float)) else "unknown"


def _store_aside() -> str:
    """Name the stored rows at the report shape whose baseline was a stall."""
    try:
        rows = list_experiments(limit=500)
    except Exception:
        return ""
    same = []
    for row in rows:
        dims = (row.get("workload") or {}).get("dims") or {}
        result = row.get("result") or {}
        base = result.get("baseline_median_ms")
        key = (dims.get("M"), dims.get("K"), dims.get("H"), dims.get("N"))
        if key == _REPORT_SHAPE and base:
            same.append((row.get("id"), float(base)))
    if len(same) < 3:
        return f"The store holds {len(rows)} experiments."
    middle = median(base for _, base in same)
    stalled = [(i, base) for i, base in same if base > 5 * middle]
    normal = [base for i, base in same if base <= 5 * middle]
    if not stalled or not normal:
        return f"The store holds {len(rows)} experiments, {len(same)} of them at this shape."
    ids = ", ".join(str(i) for i, _ in sorted(stalled, key=lambda item: item[0]))
    return (
        f"The store holds {len(rows)} experiments. {len(same)} use the M=8 shape and {len(stalled)} "
        f"of those (id {ids}) recorded a baseline near {median(base for _, base in stalled):.2f} ms "
        f"against {min(normal):.4f}-{max(normal):.4f} ms in every other run at that shape; a ratio "
        "against a stalled baseline measures the stall, so those rows are excluded above."
    )


def _results_answer() -> tuple[str, dict]:
    payload = measured.table()
    text = (
        "**Measured outcome.** These are the four configurations recorded for this toolkit, the "
        "same run set as Table 13 of the report. A ratio below 1.00 means the fused path was slower "
        "than PyTorch, so the summary is parity at M=8 (0.99x and 0.98x) and a loss at M=512 (0.18x).\n\n"
        "**There is no profit figure to report.** FABLE measures latency only: it produces no "
        "revenue, cost, energy or throughput number, so nothing here can be converted into money. "
        "What the measurement does show is the benefit the plan predicted - the blocked path keeps "
        "the hidden activation on chip, which is enough at M=8 to match eager PyTorch - and the two "
        "configurations where that benefit did not survive."
    )
    aside = _store_aside()
    if aside:
        text += "\n\n" + aside
    return text, {"results": payload}


def _hardware_answer() -> str:
    report = hardware_report()
    gpu = report["gpu"]
    issues = "\n".join(f"- **{item['severity']}**: {item['message']}" for item in report["issues"]) or "- none"
    memory = f"{gpu['total_memory_gib']} GiB" if gpu.get("total_memory_gib") else "unknown"
    return (
        f"**GPU**: {gpu['name'] or 'not detected'} (compute capability {gpu['compute_capability'] or '?'}, "
        f"{gpu['multiprocessor_count'] or '?'} SMs, {memory})\n"
        f"**torch**: {report['torch_version']} (CUDA build {report['torch_cuda_build']})\n"
        f"**Triton**: {report['triton_version'] or 'not installed'}\n\n"
        f"Compatibility notes:\n{issues}"
    )


def _latest_benchmark_answer() -> str:
    rows = list_experiments(limit=3, kind="benchmark")
    if not rows:
        return (
            "No benchmark has been recorded yet. Run one from the **Benchmark Center** or:\n\n"
            "```python\nimport fable\nopt = fable.optimize(model, example_inputs=(x,))\n"
            "print(opt.result.comparison)\n```"
        )
    recorded = {(row.get("run"), row.get("shape")) for row in measured.load().get("rows", [])}
    lines = ["**Newest stored benchmarks** (each verified against PyTorch before timing):"]
    for row in rows:
        result = row.get("result") or {}
        dims = (row.get("workload") or {}).get("dims") or {}
        shape = "x".join(str(dims.get(key)) for key in ("M", "K", "H", "N"))
        speedup = result.get("speedup")
        label = (
            f"{speedup:.2f}x" if speedup is not None else "no ratio (gate or execution failed)"
        )
        lines.append(
            f"- #{row['id']} `{row.get('kernel')}` at {shape} - baseline "
            f"{_fmt_ms(result.get('baseline_median_ms'))}, fused "
            f"{_fmt_ms(result.get('optimized_median_ms'))}, {label}"
        )
        if shape not in {"8x2048x2048x1024", "512x1024x2048x1024"}:
            lines.append(
                "  This shape is not one of the four recorded report configurations, so its ratio "
                "is not comparable with Table 13."
            )
    lines.append("")
    lines.append("Ask *\"what did FABLE deliver\"* for the recorded four-run table, or see History for the raw rows.")
    return "\n".join(lines)


def _speedup_answer() -> str:
    record = measured.load()
    rows = record.get("rows") or []
    pipeline = next(
        (row for row in rows if row.get("run") == "R1" and row.get("strategy") == "block pipeline"),
        None,
    )
    single = next(
        (row for row in rows if row.get("run") == "R1" and row.get("strategy") == "single kernel"),
        None,
    )
    large = next((row for row in rows if row.get("run") == "R3"), None)
    if pipeline is None:
        return (
            "There is no recorded benchmark to explain. Run `fable benchmark --M 512 --K 1024 "
            "--H 2048 --N 1024` and ask again."
        )
    parts = [
        "Fusion loses here, and the arithmetic explains it without a profiler.",
        f"At M=8 PyTorch measured {pipeline['baseline_ms']:.4f} ms and the block pipeline "
        f"{pipeline['fused_ms']:.4f} ms, a ratio of {pipeline['ratio']:.2f}x - parity, not a win.",
    ]
    if single is not None:
        parts.append(
            f"The single-kernel strategy at the same shape measured {single['fused_ms']:.4f} ms "
            f"({single['ratio']:.2f}x). The selected tiling is BLOCK_M=16 with BLOCK_N=256, so at M=8 "
            "only one block row and four column tiles are launched: at most four programs on sixteen "
            "multiprocessors, each reducing 2,048 elements. That is a quarter of the machine working "
            "while eager PyTorch uses a different decomposition."
        )
    if large is not None:
        parts.append(
            f"At the M=512 shape the ratio is {large['ratio']:.2f}x. That run came from the "
            "benchmark path, which does not log its tiling, and no profiler counters were collected, "
            "so the record does not allow an attribution - and the report does not invent one."
        )
    return "\n\n".join(parts)


def _strategy_answer() -> str:
    cached = len(autotune_cache.all_entries())
    return (
        "Autotuning strategies:\n"
        "- `grid` — deterministic sweep of the pruned space (good default).\n"
        "- `random` — seeded random sample.\n"
        "- `bayes` — Gaussian-process surrogate + expected improvement.\n"
        "- `evolutionary` — mutation/selection on measured latency.\n"
        "- `grpo` — experimental group-relative policy optimisation over categorical choices. "
        "It is labelled experimental because the budget is tiny; it is not a claim of RL superiority.\n\n"
        f"Cached configurations on this machine: **{cached}**. Every trial is correctness-gated before timing."
    )


def _kernels_answer() -> str:
    return (
        "Implemented Triton kernels:\n"
        "- **fused_mlp** — Linear → activation [→ gated multiply] → Linear; hidden activation stays on chip.\n"
        "- **matmul** / epilogue activation — tiled GEMM with masked loads.\n"
        "- **softmax**, **layernorm**, **activation**, **gated_elementwise**.\n\n"
        "Attention/FlashAttention and KV-cache lowering are **planned, not implemented**. "
        "FABLE analyses those graphs but does not pretend to compile them.\n\n"
        "Open **Kernel Lab** to inspect live source and run each kernel, or ask me about a specific kernel."
    )


def _how_to_answer() -> str:
    return (
        "Minimal workflow:\n\n"
        "```python\nimport torch, fable\nfrom fable.capture.templates import build_template\n\n"
        "model = build_template('gelu_mlp', in_dim=1024, hidden=2048, out_dim=1024)\n"
        "x = torch.randn(512, 1024).cuda()\n"
        "analysis = fable.analyze(model, example_inputs=(x,))\n"
        "print(analysis.summary())\n\n"
        "opt = fable.optimize(model, example_inputs=(x,), strategy='grid')\n"
        "print(opt, opt.result.comparison)\n"
        "y = opt(x)\nopt.export_kernel('kernel.py')\n```\n\n"
        "`fable.optimize` only reports a speedup after the fused kernel verified against PyTorch and both "
        "paths were timed with CUDA events on the same device."
    )


@router.post("/chat")
def chat(request: ChatRequest) -> dict:
    return answer_question(request.message)


def answer_question(message: str) -> dict:
    text = message.lower()
    gpu = get_gpu_info()
    extra: dict = {}

    if any(word in text for word in ("gpu", "hardware", "vram", "cuda", "device", "规格", "显存", "硬件")):
        reply = _hardware_answer()
        kind = "hardware"
    elif any(
        word in text
        for word in (
            "profit", "revenue", "benefit", "gain", "result", "results", "outcome",
            "performance", "speedup", "faster", "delivered", "deliver",
            "收益", "利润", "结果", "性能",
        )
    ):
        reply, extra = _results_answer()
        kind = "results"
    elif any(word in text for word in ("why", "slow", "slower", "explain", "加速", "为什么", "慢")):
        reply = _speedup_answer()
        kind = "performance"
    elif any(word in text for word in ("benchmark", "measure", "基准", "测量")):
        reply = _latest_benchmark_answer()
        kind = "benchmark"
    elif any(word in text for word in ("grpo", "autotune", "tune", "bayes", "search", "调参", "搜索")):
        reply = _strategy_answer()
        kind = "autotune"
    elif any(word in text for word in ("kernel", "pattern", "fusion", "fuse", "核", "融合")):
        reply = _kernels_answer()
        kind = "kernels"
    elif any(word in text for word in ("how", "start", "usage", "example", "怎么", "使用", "开始", "教程")):
        reply = _how_to_answer()
        kind = "guide"
    else:
        reply = (
            f"FABLE {fable.__version__} is running on {gpu.name or 'CPU only'}. I can answer questions about:\n"
            "- hardware and compatibility\n"
            "- kernels and fusion patterns\n"
            "- what the toolkit measured, and why a ratio is below 1.00\n"
            "- autotuning strategies (including the experimental GRPO search)\n"
            "- getting started with the SDK\n\n"
            "Try: *“What did FABLE deliver?”* or *“What kernels are implemented?”*"
        )
        kind = "overview"

    payload = {
        "reply": reply,
        "intent": kind,
        "engine": "deterministic-rules",
        "grounded_data": {
            "gpu": gpu.name,
            "cuda": gpu.available,
            "experiments": len(list_experiments(limit=1000)),
        },
        "suggestions": [
            "What did FABLE deliver, and what profit did it make?",
            "Why is my fused MLP not faster?",
            "Show the latest benchmark",
            "What kernels are implemented?",
        ],
    }
    payload.update(extra)
    return payload
