"""Fusion decision engine.

The engine decides between full fusion, block-level fusion and no fusion using
legality first, estimated resource feasibility second and estimated memory
traffic third. It never claims a measured speedup; those come from benchmarks.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from fable.analysis.memory import candidate_traffic, format_bytes
from fable.analysis.occupancy import feasibility, occupancy_report
from fable.compiler.patterns import FusionCandidate, PatternReport
from fable.core.device import get_gpu_info
from fable.ir import Graph
from fable.kernels.triton_ops import default_config


def _op_label(op) -> str:
    if op.kind == "linear":
        dims = f"{op.attrs.get('in_features')}→{op.attrs.get('out_features')}"
        return f"Linear ({dims})"
    if op.kind == "matmul":
        return "MatMul"
    if op.kind == "activation":
        return str(op.attrs.get("function", op.name)).upper()
    if op.kind == "multiply":
        return "Elementwise multiply"
    if op.kind == "add":
        return "Residual add"
    if op.kind == "softmax":
        return "Softmax"
    if op.kind == "layernorm":
        return "LayerNorm"
    if op.kind == "unsupported":
        return f"Unsupported ({op.name})"
    return op.kind


def _pick_config(candidate: FusionCandidate) -> tuple[dict, list[str]]:
    dims = candidate.dims
    notes = []
    if not all(dims.get(name) for name in ("M", "K", "H", "N")):
        return default_config(1, 1, 1, candidate.dtype, candidate.gated).as_dict(), [
            "Dimensions incomplete; default tile configuration selected."
        ]
    cfg = default_config(int(dims["M"]), int(dims["K"]), int(dims["N"]), candidate.dtype, candidate.gated).as_dict()
    check = feasibility(cfg, candidate.dtype, candidate.gated)
    attempts = 0
    while not check["fits"] and attempts < 4:
        attempts += 1
        if cfg["BLOCK_H"] > 16:
            cfg["BLOCK_H"] //= 2
        elif cfg["BLOCK_N"] > 16:
            cfg["BLOCK_N"] //= 2
        elif cfg["num_stages"] > 1:
            cfg["num_stages"] -= 1
        else:
            break
        check = feasibility(cfg, candidate.dtype, candidate.gated)
        notes.append(f"Reduced tile configuration to fit shared memory (attempt {attempts}).")
    if not check["fits"]:
        notes.extend(check["reasons"])
    return cfg, notes


@dataclass
class CompilePlan:
    candidate: FusionCandidate | None
    decision: str
    config: dict = field(default_factory=dict)
    reasons: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    traffic: dict = field(default_factory=dict)
    occupancy: dict = field(default_factory=dict)
    execution: dict = field(default_factory=dict)
    graphs: dict = field(default_factory=dict)
    report: PatternReport | None = None

    def as_dict(self) -> dict:
        return {
            "candidate": self.candidate.as_dict() if self.candidate else None,
            "decision": self.decision,
            "config": self.config,
            "reasons": self.reasons,
            "warnings": self.warnings,
            "traffic": self.traffic,
            "occupancy": self.occupancy,
            "execution": self.execution,
            "graphs": self.graphs,
            "patterns": self.report.as_dict() if self.report else None,
        }


def build_plan(graph: Graph, report: PatternReport, candidate: FusionCandidate | None = None) -> CompilePlan:
    candidate = candidate or report.best()
    if candidate is None:
        return CompilePlan(
            candidate=None,
            decision="no_fusion",
            reasons=["No implemented fusion pattern matched this graph."],
            execution={"executable": False, "reason": "Nothing to execute; PyTorch fallback."},
            report=report,
        )

    reasons: list[str] = []
    warnings = list(candidate.warnings)
    reasons.extend(candidate.reasons)

    if not candidate.eligible:
        return CompilePlan(
            candidate=candidate,
            decision="no_fusion",
            reasons=reasons or ["Candidate is not eligible for fusion."],
            warnings=warnings,
            execution={"executable": False, "reason": "Fusion is not legal for this candidate."},
            report=report,
        )

    config, cfg_notes = _pick_config(candidate)
    warnings.extend(cfg_notes)
    traffic = candidate_traffic(candidate)
    occupancy = occupancy_report(config, candidate.dtype, candidate.gated, candidate.kernel or "fused_mlp")
    feasible = feasibility(config, candidate.dtype, candidate.gated)
    if not feasible["fits"]:
        warnings.extend(feasible["reasons"])

    non_input_ops = {op.id for op in graph.ops if op.kind != "input"}
    covered = set(candidate.op_ids)
    full_graph = covered >= non_input_ops

    if candidate.kernel in {"softmax", "layernorm"}:
        decision = "single_op"
        reasons.append("Dedicated single-operation kernel; no cross-op fusion is required.")
    elif not feasible["fits"]:
        decision = "no_fusion"
        reasons.append("No feasible tile configuration was found for this device; keep the PyTorch path.")
    elif not full_graph:
        decision = "block_fusion"
        reasons.append(
            "Fusion is legal for this block, but the surrounding graph contains operations without "
            "lowerings. End-to-end execution requires the PyTorch fallback for those regions."
        )
    else:
        decision = "full_fusion"
        reasons.append("All graph operations are covered by the candidate; single fused kernel execution is possible.")

    if traffic.get("available"):
        reasons.append(
            f"Theoretical intermediate traffic removed: {traffic['eliminated_bytes_human']} "
            f"(hidden activation {format_bytes(traffic['hidden_tensor_bytes'])} per call)."
        )
        reasons.append(
            f"Kernel launches: {traffic['unfused']['launch_count']} → 1."
        )

    execution = {
        "executable": bool(full_graph and candidate.kernel in {"fused_mlp", "matmul_gelu"} and feasible["fits"]),
        "requires_cuda": True,
        "kernel": candidate.kernel,
        "reason": (
            "Full-graph fused execution is available."
            if full_graph and candidate.kernel in {"fused_mlp", "matmul_gelu"} and feasible["fits"]
            else "The model executor requires the candidate to cover the entire graph; use the Kernel Lab to run this kernel standalone."
        ),
    }

    graphs = build_execution_graphs(graph, candidate, config, decision)
    return CompilePlan(
        candidate=candidate,
        decision=decision,
        config=config,
        reasons=_dedupe(reasons),
        warnings=_dedupe(warnings),
        traffic=traffic,
        occupancy=occupancy,
        execution=execution,
        graphs=graphs,
        report=report,
    )


def build_execution_graphs(graph: Graph, candidate: FusionCandidate, config: dict, decision: str) -> dict:
    by_id = graph.index()
    original = []
    for op in graph.ops:
        if op.kind == "input":
            continue
        original.append(
            {
                "op_id": op.id,
                "label": _op_label(op),
                "kind": op.kind,
                "shape": list(op.tensor.shape) if op.tensor and op.tensor.shape else None,
                "dtype": op.tensor.dtype if op.tensor else None,
                "in_candidate": op.id in candidate.op_ids,
            }
        )

    optimized = []
    fused_inserted = False
    for op in graph.ops:
        if op.kind == "input":
            continue
        if op.id in candidate.op_ids:
            if not fused_inserted:
                dims = candidate.dims
                optimized.append(
                    {
                        "op_id": f"fused_{candidate.pattern}",
                        "label": (
                            f"Fused Triton kernel ({candidate.kernel})\n"
                            f"M={dims.get('M')} K={dims.get('K')} H={dims.get('H')} N={dims.get('N')}\n"
                            f"BLOCK_M={config.get('BLOCK_M')} BLOCK_N={config.get('BLOCK_N')} "
                            f"BLOCK_H={config.get('BLOCK_H')} warps={config.get('num_warps')}"
                        ),
                        "kind": "fused_kernel",
                        "shape": candidate.output_shape,
                        "dtype": candidate.dtype,
                        "in_candidate": True,
                    }
                )
                fused_inserted = True
            continue
        optimized.append(
            {
                "op_id": op.id,
                "label": _op_label(op),
                "kind": op.kind,
                "shape": list(op.tensor.shape) if op.tensor and op.tensor.shape else None,
                "dtype": op.tensor.dtype if op.tensor else None,
                "in_candidate": False,
            }
        )

    return {
        "original": original,
        "optimized": optimized,
        "decision": decision,
        "launch_count_before": len(original),
        "launch_count_after": len(optimized),
        "intermediate_tensors_before": [item for item in original if item["in_candidate"]][:-1],
    }


def _dedupe(items: list[str]) -> list[str]:
    seen = set()
    out = []
    for item in items:
        if item not in seen:
            seen.add(item)
            out.append(item)
    return out


def gpu_summary() -> dict:
    info = get_gpu_info()
    return info.as_dict()
