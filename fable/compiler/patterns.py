"""Fusion pattern detection over the FABLE IR.

Detection is structural (dataflow), not string matching. Each candidate records
the exact IR nodes it would replace, the dimensions it was able to prove, and
any condition that prevents safe fusion.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable

from fable.ir import DTYPE_BYTES, Graph, Op

SUPPORTED_ACTIVATIONS = {"gelu", "gelu_tanh", "relu", "silu"}
FUSABLE_KERNELS = {"fused_mlp", "matmul_gelu", "gated_elementwise", "softmax", "layernorm"}


@dataclass
class FusionCandidate:
    pattern: str
    label: str
    kernel: str | None
    op_ids: list[str]
    activation: str | None = None
    gated: bool = False
    dims: dict = field(default_factory=dict)
    dtype: str = "float32"
    input_shape: list | None = None
    output_shape: list | None = None
    eligible: bool = True
    reasons: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    overlaps: list[str] = field(default_factory=list)
    provenance: list[str] = field(default_factory=list)

    @property
    def is_full_mlp(self) -> bool:
        return self.kernel == "fused_mlp"

    def as_dict(self) -> dict:
        return {
            "pattern": self.pattern,
            "label": self.label,
            "kernel": self.kernel,
            "op_ids": self.op_ids,
            "activation": self.activation,
            "gated": self.gated,
            "dims": self.dims,
            "dtype": self.dtype,
            "input_shape": self.input_shape,
            "output_shape": self.output_shape,
            "eligible": self.eligible,
            "reasons": self.reasons,
            "warnings": self.warnings,
            "overlaps": self.overlaps,
            "provenance": self.provenance,
        }


@dataclass
class PatternReport:
    candidates: list[FusionCandidate] = field(default_factory=list)
    unsupported: list[dict] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    sequence: list[str] = field(default_factory=list)

    def best(self) -> FusionCandidate | None:
        eligible = [c for c in self.candidates if c.eligible]
        if not eligible:
            return None
        return max(eligible, key=lambda c: (c.kernel == "fused_mlp", len(c.op_ids)))

    def as_dict(self) -> dict:
        return {
            "candidates": [c.as_dict() for c in self.candidates],
            "unsupported": self.unsupported,
            "notes": self.notes,
            "sequence": self.sequence,
            "best": self.best().pattern if self.best() else None,
        }


def activation_of(op: Op) -> str | None:
    if op.kind != "activation":
        return None
    fn = (op.attrs or {}).get("function", op.name)
    fn = str(fn).lower()
    if fn == "gelu" and str((op.attrs or {}).get("approximate", "none")).lower() == "tanh":
        return "gelu_tanh"
    return fn if fn in SUPPORTED_ACTIVATIONS else None


def _value_consumers(graph: Graph) -> dict[str, list[Op]]:
    consumers: dict[str, list[Op]] = {}
    for op in graph.ops:
        for value in op.inputs:
            consumers.setdefault(value, []).append(op)
    return consumers


def _producers(graph: Graph) -> dict[str, Op]:
    producers: dict[str, Op] = {}
    for op in graph.ops:
        for value in op.outputs:
            producers[value] = op
    return producers


def _dims_from_linear_chain(first_linear: Op, hidden: int | None, last_linear: Op | None) -> dict:
    in_shape = first_linear.tensor.shape if first_linear.tensor else None
    m = None
    k = None
    if in_shape:
        k = in_shape[-1] if in_shape[-1] and in_shape[-1] > 0 else None
        m = 1
        for dim in in_shape[:-1]:
            dim = int(dim) if dim is not None else 0
            if dim <= 0:
                m = None
                break
            m *= dim
    n = last_linear.attrs.get("out_features") if last_linear else None
    if n is None and last_linear and last_linear.tensor and last_linear.tensor.shape:
        n = last_linear.tensor.shape[-1]
    return {"M": m, "K": k, "H": hidden, "N": n}


def _dims_from_matmul(op: Op) -> dict:
    m = None
    k = None
    n = op.tensor.shape[-1] if op.tensor and op.tensor.shape else None
    shapes = (op.attrs or {}).get("parameter_shapes") or {}
    if shapes:
        shape = next(iter(shapes.values()))
        if len(shape) == 2:
            if n is None:
                n = shape[1]
            k = shape[0]
    return {"M": m, "K": k, "H": n, "N": n}


def detect_patterns(graph: Graph) -> PatternReport:
    report = PatternReport()
    ops = graph.ops
    consumers = _value_consumers(graph)
    producers = _producers(graph)
    report.sequence = [op.kind for op in ops if op.kind != "input"]

    for op in ops:
        if not op.supported:
            report.unsupported.append(
                {
                    "op_id": op.id,
                    "kind": op.kind,
                    "name": op.name,
                    "source": op.source,
                    "reason": op.reason or "No lowering available.",
                }
            )

    matched: set[str] = set()
    candidates: list[FusionCandidate] = []

    # 1) Gated MLPs: act(gate(x)) * up(x) [-> down(...)]
    for mult in ops:
        if mult.kind != "multiply" or len(mult.inputs) < 2:
            continue
        input_producers = [producers.get(value) for value in mult.inputs]
        if len(input_producers) < 2 or any(p is None for p in input_producers):
            continue
        activation_op = next((p for p in input_producers if p and p.kind == "activation"), None)
        up_op = next((p for p in input_producers if p and p.kind == "linear"), None)
        if activation_op is None or up_op is None:
            continue
        gate_op = producers.get(activation_op.inputs[0]) if activation_op.inputs else None
        if gate_op is None or gate_op.kind != "linear":
            continue
        if gate_op.inputs and up_op.inputs and gate_op.inputs[0] != up_op.inputs[0]:
            continue
        act = activation_of(activation_op)
        if act is None:
            continue
        if len(consumers.get(activation_op.outputs[0], [])) != 1:
            continue
        if len(consumers.get(up_op.outputs[0], [])) != 1:
            continue

        down_ops = [op for op in consumers.get(mult.outputs[0], []) if op.kind == "linear"]
        down_op = down_ops[0] if len(down_ops) == 1 and len(consumers.get(mult.outputs[0], [])) == 1 else None
        hidden = gate_op.attrs.get("out_features") or (gate_op.tensor.shape[-1] if gate_op.tensor and gate_op.tensor.shape else None)
        if down_op is not None:
            op_ids = [gate_op.id, activation_op.id, up_op.id, mult.id, down_op.id]
            dims = _dims_from_linear_chain(gate_op, hidden, down_op)
            pattern = "swiglu_mlp" if act == "silu" else f"{act}_gated_mlp"
            candidate = FusionCandidate(
                pattern=pattern,
                label=f"Gated MLP ({act}) — full fusion",
                kernel="fused_mlp",
                op_ids=op_ids,
                activation=act,
                gated=True,
                dims=dims,
                dtype=(gate_op.tensor.dtype if gate_op.tensor else "float32"),
                input_shape=list(gate_op.tensor.shape) if gate_op.tensor and gate_op.tensor.shape else None,
                output_shape=list(down_op.tensor.shape) if down_op.tensor and down_op.tensor.shape else None,
                provenance=[op.source or op.id for op in (gate_op, activation_op, up_op, mult, down_op)],
            )
            _finalize_candidate(candidate, graph, report)
            candidates.append(candidate)
        else:
            op_ids = [gate_op.id, activation_op.id, up_op.id, mult.id]
            dims = _dims_from_linear_chain(gate_op, hidden, None)
            candidate = FusionCandidate(
                pattern="gated_elementwise",
                label=f"Gated activation ({act}) — elementwise fusion",
                kernel="gated_elementwise",
                op_ids=op_ids,
                activation=act,
                gated=True,
                dims=dims,
                dtype=(gate_op.tensor.dtype if gate_op.tensor else "float32"),
                input_shape=list(gate_op.tensor.shape) if gate_op.tensor and gate_op.tensor.shape else None,
                output_shape=list(mult.tensor.shape) if mult.tensor and mult.tensor.shape else None,
                provenance=[op.source or op.id for op in (gate_op, activation_op, up_op, mult)],
            )
            _finalize_candidate(candidate, graph, report)
            candidates.append(candidate)

    # 2) Plain MLP: Linear -> act -> Linear
    for down_op in ops:
        if down_op.kind != "linear" or not down_op.inputs:
            continue
        activation_op = producers.get(down_op.inputs[0])
        if activation_op is None or activation_op.kind != "activation":
            continue
        act = activation_of(activation_op)
        if act is None:
            continue
        up_op = producers.get(activation_op.inputs[0]) if activation_op.inputs else None
        if up_op is None or up_op.kind != "linear":
            continue
        if len(consumers.get(up_op.outputs[0], [])) != 1:
            continue
        if len(consumers.get(activation_op.outputs[0], [])) != 1:
            continue
        hidden = up_op.attrs.get("out_features") or (up_op.tensor.shape[-1] if up_op.tensor and up_op.tensor.shape else None)
        candidate = FusionCandidate(
            pattern=f"linear_{act}_linear",
            label=f"Linear → {act.upper()} → Linear",
            kernel="fused_mlp",
            op_ids=[up_op.id, activation_op.id, down_op.id],
            activation=act,
            gated=False,
            dims=_dims_from_linear_chain(up_op, hidden, down_op),
            dtype=(up_op.tensor.dtype if up_op.tensor else "float32"),
            input_shape=list(up_op.tensor.shape) if up_op.tensor and up_op.tensor.shape else None,
            output_shape=list(down_op.tensor.shape) if down_op.tensor and down_op.tensor.shape else None,
            provenance=[op.source or op.id for op in (up_op, activation_op, down_op)],
        )
        _finalize_candidate(candidate, graph, report)
        candidates.append(candidate)

    # 3) Linear/MatMul -> activation without a following projection
    for activation_op in ops:
        act = activation_of(activation_op)
        if act is None or not activation_op.inputs:
            continue
        linear_op = producers.get(activation_op.inputs[0])
        if linear_op is None or linear_op.kind not in {"linear", "matmul"}:
            continue
        if any(c.kind in {"linear", "multiply", "matmul"} for c in consumers.get(activation_op.outputs[0], [])):
            continue
        if linear_op.kind == "linear":
            hidden = linear_op.attrs.get("out_features") or (
                linear_op.tensor.shape[-1] if linear_op.tensor and linear_op.tensor.shape else None
            )
            dims = _dims_from_linear_chain(linear_op, hidden, None)
        else:
            dims = _dims_from_matmul(linear_op)
        candidate = FusionCandidate(
            pattern=f"{linear_op.kind}_{act}",
            label=f"{'Linear' if linear_op.kind == 'linear' else 'MatMul'} → {act.upper()} — fused epilogue",
            kernel="matmul_gelu",
            op_ids=[linear_op.id, activation_op.id],
            activation=act,
            gated=False,
            dims=dims,
            dtype=(linear_op.tensor.dtype if linear_op.tensor else "float32"),
            input_shape=list(linear_op.tensor.shape) if linear_op.tensor and linear_op.tensor.shape else None,
            output_shape=list(activation_op.tensor.shape) if activation_op.tensor and activation_op.tensor.shape else None,
            provenance=[op.source or op.id for op in (linear_op, activation_op)],
        )
        _finalize_candidate(candidate, graph, report)
        candidates.append(candidate)

    # 4) Standalone normalisation / softmax lowerings
    for op in ops:
        if op.kind == "softmax" and op.supported:
            candidate = FusionCandidate(
                pattern="softmax",
                label="Softmax (dedicated Triton kernel)",
                kernel="softmax",
                op_ids=[op.id],
                dims={"M": None, "N": op.tensor.shape[-1] if op.tensor and op.tensor.shape else None},
                dtype=(op.tensor.dtype if op.tensor else "float32"),
                input_shape=list(op.tensor.shape) if op.tensor and op.tensor.shape else None,
                output_shape=list(op.tensor.shape) if op.tensor and op.tensor.shape else None,
                provenance=[op.source or op.id],
                warnings=["Single-op lowering: no fusion is required; benefit is implementation-specific and must be measured."],
            )
            _finalize_candidate(candidate, graph, report)
            candidates.append(candidate)
        elif op.kind == "layernorm" and op.supported:
            candidate = FusionCandidate(
                pattern="layernorm",
                label="LayerNorm (dedicated Triton kernel)",
                kernel="layernorm",
                op_ids=[op.id],
                dims={"M": None, "N": op.tensor.shape[-1] if op.tensor and op.tensor.shape else None},
                dtype=(op.tensor.dtype if op.tensor else "float32"),
                input_shape=list(op.tensor.shape) if op.tensor and op.tensor.shape else None,
                output_shape=list(op.tensor.shape) if op.tensor and op.tensor.shape else None,
                provenance=[op.source or op.id],
                warnings=["Single-op lowering: fusion benefit must be measured per shape."],
            )
            _finalize_candidate(candidate, graph, report)
            candidates.append(candidate)

    # Prefer larger candidates; annotate overlaps so the UI can explain choices.
    candidates.sort(key=lambda c: len(c.op_ids), reverse=True)
    for candidate in candidates:
        ids = set(candidate.op_ids)
        candidate.overlaps = sorted({c.pattern for c in candidates if c is not candidate and ids & set(c.op_ids)})
        matched.update(ids)

    report.candidates = candidates
    if not candidates:
        report.notes.append(
            "No implemented fusion pattern was found. FABLE will not generate a kernel for this graph."
        )
    if report.unsupported:
        report.notes.append(
            f"{len(report.unsupported)} operation(s) have no lowering; those regions remain in PyTorch."
        )
    return report


def _finalize_candidate(candidate: FusionCandidate, graph: Graph, report: PatternReport) -> None:
    by_id = graph.index()
    problems: list[str] = []
    for op_id in candidate.op_ids:
        op = by_id.get(op_id)
        if op is None:
            problems.append(f"IR node {op_id} is missing.")
        elif not op.supported:
            problems.append(f"{op.kind} ({op.name}) is not supported: {op.reason}")
    if candidate.dtype not in DTYPE_BYTES:
        problems.append(f"dtype {candidate.dtype} is not supported by the kernels.")
    if candidate.kernel == "fused_mlp":
        missing = [
            name
            for name in ("M", "K", "H", "N")
            if not candidate.dims.get(name) or (isinstance(candidate.dims.get(name), int) and candidate.dims[name] <= 0)
        ]
        if missing:
            problems.append(
                "Dimensions could not be proven for "
                + ", ".join(missing)
                + ". Capture with concrete example inputs to enable code generation."
            )

    candidate.reasons = problems
    candidate.eligible = not problems

    if candidate.eligible and candidate.kernel == "fused_mlp":
        dims = candidate.dims
        dtype = candidate.dtype
        bpp = DTYPE_BYTES.get(dtype, 4)
        hidden_bytes = (dims["M"] or 0) * (dims["H"] or 0) * bpp
        candidate.reasons.append(
            f"PyTorch materializes the {dims['M']}x{dims['H']} hidden activation "
            f"({_fmt_bytes(hidden_bytes)} in {dtype}); the fused kernel keeps it on-chip."
        )
        if dims["M"] and dims["M"] < 16:
            candidate.warnings.append("Small M: kernel launch overhead may dominate; measure before claiming a speedup.")
        if dims["H"] and dims["H"] % 32 != 0:
            candidate.warnings.append("Hidden size is not a multiple of 32; boundary masking is active.")
        if dtype == "float32":
            candidate.warnings.append("FP32 uses IEEE-precision tensor-core math (input_precision='ieee'); TF32 is not used.")
    if candidate.eligible:
        if graph.outputs and any(value in graph.outputs for value in _candidate_outputs(candidate, graph)):
            candidate.reasons.append("Candidate produces a graph output (full-block fusion is executable).")
        else:
            candidate.reasons.append(
                "Candidate is an internal block; downstream operations remain in PyTorch, so end-to-end fusion is partial."
            )
        report_notes = candidate.reasons
        if any("internal block" in note for note in report_notes):
            candidate.warnings.append("This graph cannot be executed as one fused kernel without surrounding PyTorch ops.")


def _candidate_outputs(candidate: FusionCandidate, graph: Graph) -> Iterable[str]:
    by_id = graph.index()
    last_id = candidate.op_ids[-1] if candidate.op_ids else None
    if last_id and last_id in by_id:
        return by_id[last_id].outputs
    return []


def _fmt_bytes(value: float) -> str:
    if value >= 2**30:
        return f"{value / 2**30:.2f} GiB"
    if value >= 2**20:
        return f"{value / 2**20:.1f} MiB"
    if value >= 1024:
        return f"{value / 1024:.1f} KiB"
    return f"{value:.0f} B"


PATTERN_CATALOG = [
    {
        "pattern": "linear_gelu_linear",
        "label": "Linear → GELU → Linear",
        "status": "implemented",
        "kernel": "fused_mlp",
        "description": "Fully fused MLP; hidden activation never touches global memory.",
    },
    {
        "pattern": "linear_relu_linear",
        "label": "Linear → ReLU → Linear",
        "status": "implemented",
        "kernel": "fused_mlp",
        "description": "Same fused MLP kernel with a ReLU activation slot.",
    },
    {
        "pattern": "swiglu_mlp",
        "label": "SwiGLU gated MLP",
        "status": "implemented",
        "kernel": "fused_mlp",
        "description": "gate/up/down projections with SiLU gating in a single kernel.",
    },
    {
        "pattern": "geglu_mlp",
        "label": "GEGLU gated MLP",
        "status": "implemented",
        "kernel": "fused_mlp",
        "description": "GELU-gated variant of the fused gated MLP.",
    },
    {
        "pattern": "gated_elementwise",
        "label": "act(gate) * up",
        "status": "implemented",
        "kernel": "gated_elementwise",
        "description": "Second-half fusion only: reads two tensors, writes one.",
    },
    {
        "pattern": "matmul_gelu",
        "label": "Linear/MatMul → GELU",
        "status": "implemented",
        "kernel": "matmul_gelu",
        "description": "Epilogue fusion of the activation into the GEMM kernel.",
    },
    {
        "pattern": "softmax",
        "label": "Softmax",
        "status": "implemented",
        "kernel": "softmax",
        "description": "Row-wise softmax kernel with FP32 internal math.",
    },
    {
        "pattern": "layernorm",
        "label": "LayerNorm",
        "status": "implemented",
        "kernel": "layernorm",
        "description": "Row-wise LayerNorm kernel with optional affine parameters.",
    },
    {
        "pattern": "flash_attention",
        "label": "FlashAttention-style attention",
        "status": "planned",
        "kernel": None,
        "description": "Not implemented. Attention blocks are analysed and reported, but not lowered.",
    },
    {
        "pattern": "kv_cache",
        "label": "KV cache management",
        "status": "planned",
        "kernel": None,
        "description": "Not implemented. Requires a serving-runtime integration.",
    },
]


def transformer_support() -> list[dict]:
    return PATTERN_CATALOG
