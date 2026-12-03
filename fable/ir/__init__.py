"""FABLE Intermediate Representation.

The IR is a small, explicit dataflow graph. It exists so that capture (AST or
PyTorch FX), pattern matching, fusion decisions and Triton code generation share
one representation instead of passing ad-hoc dictionaries around.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Iterable

# Normalized dtypes used across the framework.
DTYPE_BYTES = {
    "float32": 4,
    "float16": 2,
    "bfloat16": 2,
    "int8": 1,
    "int4": 1,  # packed; byte math is approximate by design
    "bool": 1,
}

OPERATION_KINDS = {
    "input",
    "linear",  # x @ W^T (+ bias)
    "matmul",  # x @ W
    "activation",  # gelu / relu / silu / sigmoid
    "multiply",  # elementwise a * b (SwiGLU / GEGLU gating)
    "add",  # residual / bias add
    "softmax",
    "layernorm",
    "unsupported",
}


def normalize_dtype(dtype: Any) -> str:
    name = str(dtype).replace("torch.", "")
    aliases = {
        "float": "float32",
        "fp32": "float32",
        "fp16": "float16",
        "half": "float16",
        "bf16": "bfloat16",
    }
    return aliases.get(name, name)


@dataclass
class TensorInfo:
    shape: tuple[int, ...] | None = None
    dtype: str = "float32"
    name: str | None = None
    strides: tuple[int, ...] | None = None

    @property
    def numel(self) -> int | None:
        if self.shape is None:
            return None
        total = 1
        for dim in self.shape:
            total *= int(dim)
        return total

    @property
    def nbytes(self) -> int | None:
        numel = self.numel
        if numel is None:
            return None
        return numel * DTYPE_BYTES.get(self.dtype, 4)

    def as_dict(self) -> dict:
        return {
            "shape": list(self.shape) if self.shape else None,
            "dtype": self.dtype,
            "name": self.name,
            "nbytes": self.nbytes,
        }


@dataclass
class Op:
    """A single IR operation node."""

    id: str
    kind: str
    inputs: list[str]
    outputs: list[str]
    name: str = ""
    attrs: dict[str, Any] = field(default_factory=dict)
    tensor: TensorInfo | None = None
    source: str | None = None  # FX node name / source line hint
    supported: bool = True
    reason: str | None = None

    def as_dict(self) -> dict:
        return {
            "id": self.id,
            "kind": self.kind,
            "name": self.name or self.id,
            "inputs": list(self.inputs),
            "outputs": list(self.outputs),
            "attrs": _jsonable(self.attrs),
            "tensor": self.tensor.as_dict() if self.tensor else None,
            "source": self.source,
            "supported": self.supported,
            "reason": self.reason,
        }


def _jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


@dataclass
class Graph:
    ops: list[Op] = field(default_factory=list)
    inputs: list[str] = field(default_factory=list)
    outputs: list[str] = field(default_factory=list)
    meta: dict[str, Any] = field(default_factory=dict)

    def add(self, op: Op) -> Op:
        self.ops.append(op)
        return op

    def get(self, op_id: str) -> Op:
        index = self.index()
        if op_id not in index:
            raise KeyError(f"Unknown IR op {op_id!r}")
        return index[op_id]

    def index(self) -> dict[str, Op]:
        return {op.id: op for op in self.ops}

    def producer_of(self, value: str) -> Op | None:
        for op in self.ops:
            if value in op.outputs:
                return op
        return None

    def consumers_of(self, op_id: str) -> list[Op]:
        op = self.get(op_id)
        consumers = []
        for candidate in self.ops:
            if set(candidate.inputs) & set(op.outputs):
                consumers.append(candidate)
        return consumers

    def supported(self) -> bool:
        return all(op.supported for op in self.ops if op.kind != "input")

    def unsupported_ops(self) -> list[Op]:
        return [op for op in self.ops if not op.supported]

    def topological(self) -> list[Op]:
        # Capture builds the graph in execution order already; validate anyway.
        seen: set[str] = set()
        ordered: list[Op] = []
        remaining = list(self.ops)

        def ready(op: Op) -> bool:
            return all(value in seen for value in op.inputs if self.producer_of(value))

        while remaining:
            progressed = False
            for op in list(remaining):
                if ready(op):
                    ordered.append(op)
                    seen.update(op.outputs)
                    remaining.remove(op)
                    progressed = True
            if not progressed:
                raise ValueError("IR graph contains a cycle")
        return ordered

    def as_dict(self) -> dict:
        return {
            "inputs": list(self.inputs),
            "outputs": list(self.outputs),
            "ops": [op.as_dict() for op in self.ops],
            "meta": _jsonable(self.meta),
        }

    def pretty(self) -> list[str]:
        lines = []
        for op in self.ops:
            shape = op.tensor.shape if op.tensor else None
            dtype = op.tensor.dtype if op.tensor else "?"
            lines.append(
                f"{op.id:<12} {op.kind:<11} {str(shape or ''):<20} {dtype:<9} "
                f"{op.name or ''}"
            )
        return lines


class GraphBuilder:
    """Convenience builder with deterministic value naming."""

    def __init__(self, name: str = "graph"):
        self.graph = Graph(meta={"name": name})
        self._counter = 0
        self._values: dict[str, TensorInfo] = {}

    def _next_id(self) -> str:
        self._counter += 1
        return f"op{self._counter}"

    def add_input(self, name: str, tensor: TensorInfo) -> str:
        op = Op(id=f"input_{name}", kind="input", inputs=[], outputs=[name], name=name, tensor=tensor)
        self.graph.add(op)
        self.graph.inputs.append(name)
        self._values[name] = tensor
        return name

    def add(
        self,
        kind: str,
        inputs: list[str],
        out: TensorInfo,
        name: str = "",
        attrs: dict | None = None,
        source: str | None = None,
        supported: bool = True,
        reason: str | None = None,
    ) -> str:
        op_id = self._next_id()
        out_name = f"{op_id}_out"
        out = TensorInfo(shape=out.shape, dtype=out.dtype, name=out_name)
        op = Op(
            id=op_id,
            kind=kind,
            inputs=list(inputs),
            outputs=[out_name],
            name=name or kind,
            attrs=attrs or {},
            tensor=out,
            source=source,
            supported=supported,
            reason=reason,
        )
        self.graph.add(op)
        self._values[out_name] = out
        return out_name

    def mark_output(self, value: str) -> None:
        if value not in self.graph.outputs:
            self.graph.outputs.append(value)

    def value_info(self, value: str) -> TensorInfo | None:
        return self._values.get(value)


def linear_shape(shape: tuple[int, ...], out_features: int) -> tuple[int, ...]:
    """Shape of a linear layer applied to the trailing dimension of ``shape``."""
    if not shape:
        return (out_features,)
    return tuple(shape[:-1]) + (out_features,)


def matmul_shape(a: tuple[int, ...], b: tuple[int, ...]) -> tuple[int, ...] | None:
    if len(a) < 2 or len(b) < 2:
        return None
    if a[-1] != b[-2]:
        return None
    return tuple(a[:-1]) + (b[-1],)


def activation_tensor(shape: tuple[int, ...], dtype: str) -> TensorInfo:
    return TensorInfo(shape=shape, dtype=dtype)


def iter_intermediates(graph: Graph) -> Iterable[Op]:
    """Ops whose outputs are consumed by another op (materialized intermediates)."""
    consumers: set[str] = set()
    for op in graph.ops:
        consumers.update(op.inputs)
    for op in graph.ops:
        if op.kind == "input":
            continue
        if any(out in consumers for out in op.outputs):
            yield op
