"""Static analysis of Python model sources.

This is a real AST analysis: ``__init__`` module assignments are resolved,
``forward`` is walked statement by statement, and each supported call becomes an
IR step with provenance (line number and source snippet). Operations without a
lowering are reported with an explicit reason instead of being silently dropped.

Static analysis never claims to know runtime tensor shapes it cannot derive.
"""

from __future__ import annotations

import ast
import textwrap
from dataclasses import dataclass, field
from typing import Any

from fable.ir import Graph, GraphBuilder, TensorInfo, linear_shape


@dataclass
class ModuleInfo:
    name: str
    type: str
    attrs: dict[str, Any] = field(default_factory=dict)
    lineno: int = 0

    def as_dict(self) -> dict:
        return {"name": self.name, "type": self.type, "attrs": self.attrs, "lineno": self.lineno}


@dataclass
class AstStep:
    id: str
    op: str
    lineno: int
    snippet: str
    module: str | None = None
    function: str | None = None
    attrs: dict[str, Any] = field(default_factory=dict)
    input_ids: list[str] = field(default_factory=list)
    supported: bool = True
    reason: str | None = None

    def as_dict(self) -> dict:
        return {
            "id": self.id,
            "op": self.op,
            "lineno": self.lineno,
            "snippet": self.snippet,
            "module": self.module,
            "function": self.function,
            "attrs": self.attrs,
            "input_ids": self.input_ids,
            "supported": self.supported,
            "reason": self.reason,
        }


@dataclass
class AstAnalysis:
    ok: bool
    class_name: str | None = None
    classes: list[str] = field(default_factory=list)
    modules: dict[str, ModuleInfo] = field(default_factory=dict)
    steps: list[AstStep] = field(default_factory=list)
    sequence: list[str] = field(default_factory=list)
    unsupported: list[dict] = field(default_factory=list)
    outputs: list[str] = field(default_factory=list)
    const_env: dict[str, Any] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)
    error: str | None = None
    source: str | None = None

    @property
    def supported(self) -> bool:
        return self.ok and not self.unsupported

    def to_graph(self) -> Graph:
        builder = GraphBuilder(name=self.class_name or "ast_graph")
        current: dict[str, TensorInfo] = {}
        step_values: dict[str, str] = {}

        # First dimension is symbolic (-1): static analysis cannot know batch/seq.
        first_linear = next((s for s in self.steps if s.op == "linear"), None)
        in_features = (
            first_linear.attrs.get("in_features") if first_linear else None
        )
        input_shape = (-1, int(in_features)) if in_features else None
        input_value = builder.add_input("x", TensorInfo(shape=input_shape, dtype="float32"))
        step_values["arg:x"] = input_value
        current[input_value] = TensorInfo(shape=input_shape, dtype="float32")

        def value_for(step_id: str) -> str:
            return step_values.get(step_id, input_value)

        def info_for(value: str) -> TensorInfo:
            return current.get(value, TensorInfo(shape=input_shape, dtype="float32"))

        for step in self.steps:
            if step.op == "unsupported":
                out_info = TensorInfo(shape=None, dtype="float32")
                value = builder.add(
                    "unsupported",
                    [value_for(v) for v in step.input_ids],
                    out_info,
                    name=step.snippet,
                    attrs={"reason": step.reason},
                    source=f"line {step.lineno}",
                    supported=False,
                    reason=step.reason,
                )
                step_values[step.id] = value
                current[value] = out_info
                continue

            in_values = [value_for(v) for v in step.input_ids] or [input_value]
            first_info = info_for(in_values[0])
            shape = first_info.shape

            if step.op == "linear":
                in_f = step.attrs.get("in_features")
                out_f = step.attrs.get("out_features")
                if shape and out_f:
                    out_shape = linear_shape(shape, int(out_f))
                elif out_f:
                    out_shape = (-1, int(out_f))
                else:
                    out_shape = None
                info = TensorInfo(shape=out_shape, dtype=first_info.dtype)
            elif step.op == "matmul":
                info = TensorInfo(shape=None, dtype=first_info.dtype)
            else:
                info = TensorInfo(shape=shape, dtype=first_info.dtype)

            value = builder.add(
                step.op,
                in_values,
                info,
                name=step.function or step.module or step.op,
                attrs=step.attrs,
                source=f"line {step.lineno}",
                supported=True,
            )
            step_values[step.id] = value
            current[value] = info

        for out_id in self.outputs:
            builder.mark_output(value_for(out_id))
        return builder.graph

    def as_dict(self, include_graph: bool = True) -> dict:
        payload = {
            "ok": self.ok,
            "class_name": self.class_name,
            "classes": self.classes,
            "modules": {k: v.as_dict() for k, v in self.modules.items()},
            "steps": [s.as_dict() for s in self.steps],
            "sequence": self.sequence,
            "unsupported": self.unsupported,
            "outputs": self.outputs,
            "const_env": self.const_env,
            "notes": self.notes,
            "error": self.error,
            "supported": self.supported,
        }
        if include_graph:
            payload["graph"] = self.to_graph().as_dict()
        return payload


_MODULE_TYPES = {
    "Linear": "linear",
    "GELU": "activation",
    "ReLU": "activation",
    "SiLU": "activation",
    "Sigmoid": "activation",
    "Tanh": "activation",
    "Softmax": "softmax",
    "LayerNorm": "layernorm",
    "Identity": "identity",
    "Sequential": "sequential",
    "Dropout": "dropout",
    "MultiheadAttention": "attention",
}

_ACTIVATION_FUNCTIONS = {"gelu", "relu", "silu", "sigmoid", "tanh"}
_LAYOUT_METHODS = {
    "view",
    "reshape",
    "transpose",
    "permute",
    "chunk",
    "split",
    "contiguous",
    "unsqueeze",
    "squeeze",
    "flatten",
    "to",
    "type",
    "half",
    "float",
}


class _Evaluator:
    """Walks ``forward`` and emits steps with dependency tracking."""

    def __init__(self, analysis: AstAnalysis, class_name: str):
        self.a = analysis
        self.class_name = class_name
        self.var_values: dict[str, str] = {}
        self.step_values: dict[str, str] = {}
        self.value_steps: dict[str, AstStep] = {}
        self._counter = 0

    # -- infrastructure -------------------------------------------------------

    def new_step(
        self,
        op: str,
        node: ast.AST,
        input_ids: list[str],
        module: str | None = None,
        function: str | None = None,
        attrs: dict | None = None,
        supported: bool = True,
        reason: str | None = None,
    ) -> str:
        self._counter += 1
        step_id = f"s{self._counter}"
        step = AstStep(
            id=step_id,
            op=op,
            lineno=getattr(node, "lineno", 0),
            snippet=self.snippet(node),
            module=module,
            function=function,
            attrs=attrs or {},
            input_ids=input_ids,
            supported=supported,
            reason=reason,
        )
        self.a.steps.append(step)
        self.value_steps[step_id] = step
        if not supported:
            self.a.unsupported.append(
                {"lineno": step.lineno, "code": step.snippet, "reason": reason or "unsupported"}
            )
        cell = f"_v{step_id}"
        self.step_values[step_id] = cell
        return cell

    def snippet(self, node: ast.AST) -> str:
        if self.a.source:
            try:
                return ast.get_source_segment(self.a.source, node) or ast.unparse(node)
            except Exception:
                pass
        try:
            return ast.unparse(node)
        except Exception:
            return type(node).__name__

    def value_inputs(self, values: list[str]) -> list[str]:
        out = []
        for value in values:
            step = self.value_steps.get(value.lstrip("_")) if value else None
            out.append(step.id if step else "arg:x")
        return out

    # -- expressions ----------------------------------------------------------

    def eval(self, node: ast.AST) -> str | None:
        if isinstance(node, ast.Name):
            if node.id in self.var_values:
                return self.var_values[node.id]
            self.a.notes.append(f"Variable '{node.id}' is not defined in the analysed scope.")
            return None
        if isinstance(node, ast.Constant):
            return None
        if isinstance(node, ast.Attribute):
            # self.scale and similar scalar constants
            if isinstance(node.value, ast.Name) and node.value.id == "self":
                if node.attr in self.a.const_env:
                    return None
            return None
        if isinstance(node, ast.Call):
            return self.eval_call(node)
        if isinstance(node, ast.BinOp):
            return self.eval_binop(node)
        if isinstance(node, (ast.Tuple, ast.List)):
            for elt in node.elts:
                self.eval(elt)
            return None
        if isinstance(node, ast.Subscript):
            self.eval(node.value)
            self.new_step(
                "unsupported",
                node,
                self.value_inputs([self.eval(node.value) or ""]),
                supported=False,
                reason="Indexing/selection is not fused; PyTorch fallback is required for this node.",
            )
            return None
        self.new_step(
            "unsupported",
            node,
            [],
            supported=False,
            reason=f"Unsupported Python expression '{type(node).__name__}'.",
        )
        return None

    def eval_call(self, node: ast.Call) -> str | None:
        func = node.func

        # self.module(...)
        if isinstance(func, ast.Attribute) and isinstance(func.value, ast.Name) and func.value.id == "self":
            return self.call_module(node, func.attr)

        # F.gelu(...), torch.matmul(...), nn.functional.softmax(...)
        dotted = self.dotted_name(func)
        if dotted is not None:
            short = dotted.split(".")[-1]
            if short in _ACTIVATION_FUNCTIONS:
                inputs = self.value_inputs([self.eval(a) or "" for a in node.args][:1])
                attrs = {"function": short}
                if short == "gelu":
                    attrs["approximate"] = self.kwarg(node, "approximate", "none")
                return self.new_step("activation", node, inputs, function=short, attrs=attrs)
            if short in {"matmul", "mm", "bmm"}:
                inputs = self.value_inputs([self.eval(a) or "" for a in node.args][:2])
                return self.new_step("matmul", node, inputs, function=short)
            if short == "linear":
                inputs = self.value_inputs([self.eval(a) or "" for a in node.args][:1])
                return self.new_step(
                    "linear",
                    node,
                    inputs,
                    function="F.linear",
                    attrs={"in_features": None, "out_features": None, "bias": len(node.args) > 2},
                )
            if short == "softmax":
                inputs = self.value_inputs([self.eval(a) or "" for a in node.args][:1])
                dim = self.kwarg(node, "dim", -1)
                if dim is None and len(node.args) > 1:
                    dim = self.const(node.args[1])
                return self.new_step("softmax", node, inputs, function="softmax", attrs={"dim": dim})
            if short == "layer_norm":
                inputs = self.value_inputs([self.eval(a) or "" for a in node.args][:1])
                return self.new_step("layernorm", node, inputs, function="layer_norm", attrs={})
            if short == "dropout":
                inner = self.eval(node.args[0]) if node.args else None
                return inner
            if short in {"chunk", "split", "transpose", "permute", "cat", "stack", "scaled_dot_product_attention"}:
                self.new_step(
                    "unsupported",
                    node,
                    self.value_inputs([self.eval(a) or "" for a in node.args if not isinstance(a, ast.Constant)]),
                    function=short,
                    supported=False,
                    reason=f"'{dotted}' is not lowered to a FABLE kernel; this region must run in PyTorch.",
                )
                return None
            self.new_step(
                "unsupported",
                node,
                self.value_inputs([self.eval(a) or "" for a in node.args if not isinstance(a, ast.Constant)]),
                function=dotted,
                supported=False,
                reason=f"No FABLE lowering for function '{dotted}'.",
            )
            return None

        # x.method(...)
        if isinstance(func, ast.Attribute):
            method = func.attr
            self.eval(func.value)
            if method in _LAYOUT_METHODS:
                self.new_step(
                    "unsupported",
                    node,
                    self.value_inputs([self.eval(func.value) or ""]),
                    function=f".{method}",
                    supported=False,
                    reason=f"Tensor layout method '.{method}()' is not fused; PyTorch executes this node.",
                )
                return None
            self.new_step(
                "unsupported",
                node,
                self.value_inputs([self.eval(func.value) or ""]),
                function=f".{method}",
                supported=False,
                reason=f"Unknown tensor method '.{method}()'.",
            )
            return None

        self.new_step(
            "unsupported",
            node,
            [],
            function=self.snippet(func),
            supported=False,
            reason="Call target is not a recognised module or torch function.",
        )
        return None

    def call_module(self, node: ast.Call, name: str) -> str | None:
        info = self.a.modules.get(name)
        if info is None:
            self.new_step(
                "unsupported",
                node,
                [],
                module=name,
                supported=False,
                reason=f"'self.{name}' is not a module defined in __init__; dependency cannot be resolved statically.",
            )
            return None
        if info.type == "linear":
            inputs = self.value_inputs([self.eval(a) or "" for a in node.args][:1])
            return self.new_step("linear", node, inputs, module=name, attrs=dict(info.attrs))
        if info.type == "activation":
            inputs = self.value_inputs([self.eval(a) or "" for a in node.args][:1])
            return self.new_step("activation", node, inputs, module=name, attrs=dict(info.attrs))
        if info.type == "softmax":
            inputs = self.value_inputs([self.eval(a) or "" for a in node.args][:1])
            return self.new_step("softmax", node, inputs, module=name, attrs=dict(info.attrs))
        if info.type == "layernorm":
            inputs = self.value_inputs([self.eval(a) or "" for a in node.args][:1])
            return self.new_step("layernorm", node, inputs, module=name, attrs=dict(info.attrs))
        if info.type == "identity":
            return self.eval(node.args[0]) if node.args else None
        if info.type == "dropout":
            return self.eval(node.args[0]) if node.args else None
        if info.type == "sequential":
            self.new_step(
                "unsupported",
                node,
                self.value_inputs([self.eval(a) or "" for a in node.args][:1]),
                module=name,
                supported=False,
                reason="nn.Sequential is not flattened by static analysis; use FX capture to inspect its contents.",
            )
            return None
        if info.type == "attention":
            self.new_step(
                "unsupported",
                node,
                self.value_inputs([self.eval(a) or "" for a in node.args][:1]),
                module=name,
                supported=False,
                reason="MultiheadAttention is not lowered by FABLE.",
            )
            return None
        return None

    def eval_binop(self, node: ast.BinOp) -> str | None:
        left = self.eval(node.left)
        right = self.eval(node.right)
        values = self.value_inputs([left or "", right or ""])

        if isinstance(node.op, ast.Mult):
            gate = None
            up = None
            for candidate in (left, right):
                step = self.value_steps.get((candidate or "").lstrip("_"))
                if step and step.op == "activation":
                    gate = step
                elif step and step.op == "linear":
                    up = step
            attrs = {}
            if gate is not None and up is not None:
                attrs = {"activation": gate.attrs.get("function"), "gated": True}
            else:
                attrs = {"gated": False}
            return self.new_step("multiply", node, values, attrs=attrs)

        if isinstance(node.op, ast.MatMult):
            return self.new_step("matmul", node, values, function="@")

        if isinstance(node.op, ast.Add):
            return self.new_step("add", node, values)

        self.new_step(
            "unsupported",
            node,
            values,
            supported=False,
            reason=f"Binary operator '{type(node.op).__name__}' is not lowered to a FABLE kernel.",
        )
        return None

    # -- name resolution ------------------------------------------------------

    def dotted_name(self, node: ast.AST) -> str | None:
        parts: list[str] = []
        while isinstance(node, ast.Attribute):
            parts.append(node.attr)
            node = node.value
        if isinstance(node, ast.Name):
            parts.append(node.id)
            return ".".join(reversed(parts))
        return None

    def kwarg(self, node: ast.Call, key: str, default=None):
        for kw in node.keywords:
            if kw.arg == key:
                return self.const(kw.value)
        return default

    def const(self, node: ast.AST):
        if isinstance(node, ast.Constant):
            return node.value
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
            inner = self.const(node.operand)
            return -inner if isinstance(inner, (int, float)) else None
        if isinstance(node, ast.Name):
            return self.a.const_env.get(node.id)
        if isinstance(node, ast.BinOp):
            left = self.const(node.left)
            right = self.const(node.right)
            try:
                if isinstance(node.op, ast.Pow):
                    return left**right
                if isinstance(node.op, ast.Mult):
                    return left * right
                if isinstance(node.op, ast.Div):
                    return left / right
                if isinstance(node.op, ast.Add):
                    return left + right
                if isinstance(node.op, ast.Sub):
                    return left - right
            except Exception:
                return None
        return None


class AstAnalyzer:
    def analyze(self, source: str) -> AstAnalysis:
        analysis = AstAnalysis(ok=False, source=source)
        try:
            tree = ast.parse(textwrap.dedent(source))
        except SyntaxError as exc:
            analysis.error = f"SyntaxError: {exc.msg} (line {exc.lineno})"
            return analysis

        classes = [n for n in tree.body if isinstance(n, ast.ClassDef)]
        analysis.classes = [c.name for c in classes]
        target = next(
            (c for c in classes if any(isinstance(b, ast.FunctionDef) and b.name == "forward" for b in c.body)),
            None,
        )
        if target is None:
            analysis.error = "No class with a forward() method was found in the supplied source."
            return analysis
        analysis.class_name = target.name

        init = next((b for b in target.body if isinstance(b, ast.FunctionDef) and b.name == "__init__"), None)
        forward = next(b for b in target.body if isinstance(b, ast.FunctionDef) and b.name == "forward")

        if init is not None:
            self._collect_init(analysis, init)
        else:
            analysis.notes.append("No __init__ found; module dependencies cannot be inferred.")

        self._collect_forward_args(analysis, forward)
        evaluator = _Evaluator(analysis, target.name)
        self._walk_forward(analysis, evaluator, forward)

        analysis.sequence = [step.op for step in analysis.steps if step.op != "unsupported"]
        if any(step.op == "unsupported" for step in analysis.steps):
            analysis.sequence.append("unsupported")
        analysis.notes.append(
            "AST analysis is static: runtime shapes, aliasing and dynamic control flow require FX capture or actual execution."
        )
        analysis.ok = True
        return analysis

    # -- __init__ -------------------------------------------------------------

    def _collect_init(self, analysis: AstAnalysis, init: ast.FunctionDef) -> None:
        for arg, default in self._arg_defaults(init):
            value = self._literal(default) if default is not None else None
            if value is not None:
                analysis.const_env[arg] = value

        for stmt in ast.walk(init):
            if not isinstance(stmt, (ast.Assign, ast.AnnAssign)):
                continue
            targets = [stmt.target] if isinstance(stmt, ast.AnnAssign) else list(stmt.targets)
            value = stmt.value
            if value is None:
                continue
            for target in targets:
                if isinstance(target, ast.Attribute) and isinstance(target.value, ast.Name) and target.value.id == "self":
                    resolved = self._literal(value, analysis.const_env)
                    if resolved is not None:
                        analysis.const_env[f"self.{target.attr}"] = resolved
                        analysis.const_env[target.attr] = resolved
                    info = self._module_info(target.attr, value, analysis, getattr(stmt, "lineno", 0))
                    if info is not None:
                        analysis.modules[target.attr] = info

    def _arg_defaults(self, fn: ast.FunctionDef):
        args = fn.args.args
        defaults = fn.args.defaults
        offset = len(args) - len(defaults)
        for index, arg in enumerate(args):
            if arg.arg == "self":
                continue
            default = defaults[index - offset] if index >= offset else None
            yield arg.arg, default

    def _module_info(self, name: str, value: ast.AST, analysis: AstAnalysis, lineno: int) -> ModuleInfo | None:
        if not isinstance(value, ast.Call):
            return None
        dotted = _Evaluator(analysis, "").dotted_name(value.func)
        if dotted is None:
            return None
        cls = dotted.split(".")[-1]
        kind = _MODULE_TYPES.get(cls)
        if kind is None:
            return None
        attrs: dict[str, Any] = {}
        if kind == "linear":
            in_f = self._const_arg(value, 0, "in_features", analysis.const_env)
            out_f = self._const_arg(value, 1, "out_features", analysis.const_env)
            bias = self._const_arg(value, 2, "bias", analysis.const_env)
            attrs = {"in_features": in_f, "out_features": out_f, "bias": True if bias is None else bool(bias)}
        elif kind == "activation":
            attrs = {"function": cls.lower()}
            if cls == "GELU":
                approx = next((kw.value.value for kw in value.keywords if kw.arg == "approximate" and isinstance(kw.value, ast.Constant)), "none")
                attrs["approximate"] = approx
        elif kind == "softmax":
            dim = self._const_arg(value, 0, "dim", analysis.const_env)
            attrs = {"dim": dim if dim is not None else -1}
        elif kind == "layernorm":
            shape = self._const_arg(value, 0, "normalized_shape", analysis.const_env)
            if isinstance(shape, (list, tuple)):
                attrs["normalized_shape"] = list(shape)
            elif shape is not None:
                attrs["normalized_shape"] = [shape]
            eps = self._const_arg(value, 1, "eps", analysis.const_env)
            attrs["eps"] = eps if eps is not None else 1e-5
        return ModuleInfo(name=name, type=kind, attrs=attrs, lineno=lineno)

    def _const_arg(self, call: ast.Call, position: int, keyword: str, env: dict):
        if len(call.args) > position:
            value = self._literal(call.args[position], env)
            if value is not None:
                return value
        for kw in call.keywords:
            if kw.arg == keyword:
                return self._literal(kw.value, env)
        return None

    def _literal(self, node: ast.AST | None, env: dict | None = None):
        if node is None:
            return None
        if isinstance(node, ast.Constant):
            return node.value
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
            inner = self._literal(node.operand, env)
            return -inner if isinstance(inner, (int, float)) else None
        if isinstance(node, ast.List):
            return [self._literal(e, env) for e in node.elts]
        if isinstance(node, ast.Tuple):
            return tuple(self._literal(e, env) for e in node.elts)
        if isinstance(node, ast.Name) and env and node.id in env:
            return env[node.id]
        if isinstance(node, ast.BinOp):
            left = self._literal(node.left, env)
            right = self._literal(node.right, env)
            try:
                if isinstance(node.op, ast.Pow):
                    return left**right
                if isinstance(node.op, ast.Mult):
                    return left * right
                if isinstance(node.op, ast.Div):
                    return left / right
            except Exception:
                return None
        return None

    # -- forward --------------------------------------------------------------

    def _collect_forward_args(self, analysis: AstAnalysis, forward: ast.FunctionDef) -> None:
        args = [a.arg for a in forward.args.args if a.arg != "self"]
        if args:
            analysis.notes.append(f"forward() parameters: {', '.join(args)} (first is treated as the tensor input).")
        if forward.args.vararg or forward.args.kwarg:
            analysis.notes.append("Variadic forward() arguments are not supported by static analysis.")

    def _walk_forward(self, analysis: AstAnalysis, evaluator: _Evaluator, forward: ast.FunctionDef) -> None:
        for stmt in forward.body:
            if isinstance(stmt, ast.Assign):
                value = evaluator.eval(stmt.value)
                for target in stmt.targets:
                    if isinstance(target, ast.Name):
                        evaluator.var_values[target.id] = value
                    elif isinstance(target, ast.Tuple):
                        for elt in target.elts:
                            if isinstance(elt, ast.Name):
                                evaluator.var_values[elt.id] = value
            elif isinstance(stmt, ast.AnnAssign):
                value = evaluator.eval(stmt.value) if stmt.value is not None else None
                if isinstance(stmt.target, ast.Name):
                    evaluator.var_values[stmt.target.id] = value
            elif isinstance(stmt, ast.Return):
                value = evaluator.eval(stmt.value) if stmt.value is not None else None
                if value is not None:
                    analysis.outputs.append(value)
            elif isinstance(stmt, ast.Expr):
                evaluator.eval(stmt.value)
            elif isinstance(stmt, ast.Pass):
                continue
            else:
                analysis.unsupported.append(
                    {
                        "lineno": getattr(stmt, "lineno", 0),
                        "code": evaluator.snippet(stmt),
                        "reason": f"Statement type '{type(stmt).__name__}' is not analysed; control flow requires manual review.",
                    }
                )


def analyze_source(source: str) -> AstAnalysis:
    return AstAnalyzer().analyze(source)


def analyze_file(path: str) -> AstAnalysis:
    with open(path, "r", encoding="utf-8") as handle:
        return analyze_source(handle.read())
