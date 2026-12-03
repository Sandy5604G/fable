"""PyTorch FX based capture: model -> FX graph -> FABLE IR.

FX is used because it represents *actual* dataflow, including parameter
dependencies that pure source inspection cannot see. Shapes are obtained by
running ``ShapeProp`` with real example inputs (no fake shapes).
"""

from __future__ import annotations

import inspect
from dataclasses import dataclass, field
from typing import Any

import torch
import torch.fx as fx

from fable.core.device import is_cuda_available
from fable.core.errors import CaptureError
from fable.ir import (
    DTYPE_BYTES,
    Graph,
    GraphBuilder,
    TensorInfo,
    activation_tensor,
    linear_shape,
    matmul_shape,
    normalize_dtype,
)


@dataclass
class CaptureResult:
    graph: Graph
    model_class: str | None = None
    model_source: str | None = None
    fx_code: str | None = None
    param_shapes: dict[str, tuple[int, ...]] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)
    example_shapes: list[tuple[int, ...]] = field(default_factory=list)

    def as_dict(self) -> dict:
        return {
            "graph": self.graph.as_dict(),
            "model_class": self.model_class,
            "model_source": self.model_source,
            "fx_code": self.fx_code,
            "param_shapes": {k: list(v) for k, v in self.param_shapes.items()},
            "notes": self.notes,
            "example_shapes": [list(s) for s in self.example_shapes],
        }


def _callable_name(target: Any) -> str:
    module = getattr(target, "__module__", "") or ""
    name = getattr(target, "__name__", None) or getattr(target, "__qualname__", "") or str(target)
    return f"{module}.{name}".strip(".")


def _normalize_dtype_from_meta(meta) -> str:
    if meta is None:
        return "float32"
    return normalize_dtype(meta.dtype)


def _shape_from_meta(meta) -> tuple[int, ...] | None:
    if meta is None:
        return None
    try:
        return tuple(int(d) for d in meta.shape)
    except Exception:
        return None


def _param_shape(gm: fx.GraphModule, target: Any) -> tuple[int, ...] | None:
    try:
        obj = gm.get_parameter(target)
        return tuple(int(d) for d in obj.shape)
    except Exception:
        try:
            obj = getattr(gm, str(target))
            return tuple(int(d) for d in obj.shape)
        except Exception:
            return None


class FxCapturer:
    """Capture a concrete ``nn.Module`` into the FABLE IR."""

    def capture(self, model: torch.nn.Module, example_inputs: tuple) -> CaptureResult:
        if not isinstance(model, torch.nn.Module):
            raise CaptureError("capture() expects a torch.nn.Module instance")
        if not example_inputs:
            raise CaptureError("At least one example input tensor is required for FX capture")

        notes: list[str] = []
        try:
            traced = fx.symbolic_trace(model)
        except Exception as exc:  # control flow, dynamic shapes, etc.
            raise CaptureError(
                "torch.fx.symbolic_trace failed: "
                f"{exc}. Models with data-dependent control flow must be rewritten with a "
                "supported static forward() or analysed through the AST-only path."
            ) from exc

        try:
            from torch.fx.passes.shape_prop import ShapeProp

            was_training = model.training
            model.eval()
            try:
                with torch.no_grad():
                    ShapeProp(traced).propagate(*example_inputs)
            finally:
                model.train(was_training)
            notes.append("Shapes propagated with torch.fx ShapeProp using the supplied example inputs.")
        except Exception as exc:
            notes.append(
                f"ShapeProp failed ({exc}); tensor shapes are inferred from linear layer weights where possible."
            )

        graph = self._build_ir(traced, example_inputs, notes)
        param_shapes: dict[str, tuple[int, ...]] = {}
        for node in traced.graph.nodes:
            if node.op == "get_attr":
                shape = _param_shape(traced, node.target)
                if shape:
                    param_shapes[str(node.target)] = shape

        source = None
        try:
            source = inspect.getsource(model.__class__)
        except Exception:
            source = None

        return CaptureResult(
            graph=graph,
            model_class=model.__class__.__name__,
            model_source=source,
            fx_code=str(traced.code),
            param_shapes=param_shapes,
            notes=notes,
            example_shapes=[tuple(t.shape) for t in example_inputs if isinstance(t, torch.Tensor)],
        )

    def _build_ir(self, gm: fx.GraphModule, example_inputs: tuple, notes: list[str]) -> Graph:
        builder = GraphBuilder(name=gm.__class__.__name__)
        value_map: dict[str, str] = {}
        tensor_map: dict[str, TensorInfo] = {}
        output_values: list[str] = []

        for index, node in enumerate(gm.graph.nodes):
            if node.op == "placeholder":
                meta = node.meta.get("tensor_meta")
                if meta is not None:
                    info = TensorInfo(
                        shape=_shape_from_meta(meta),
                        dtype=_normalize_dtype_from_meta(meta),
                        name=node.name,
                    )
                elif index < len(example_inputs) and isinstance(example_inputs[index], torch.Tensor):
                    tensor = example_inputs[index]
                    info = TensorInfo(shape=tuple(tensor.shape), dtype=normalize_dtype(tensor.dtype), name=node.name)
                else:
                    info = TensorInfo(shape=None, dtype="float32", name=node.name)
                value = builder.add_input(node.name, info)
                value_map[node.name] = value
                tensor_map[node.name] = info
                continue

            if node.op == "get_attr":
                continue

            if node.op == "output":
                args = node.args[0] if node.args else None
                output_values.extend(self._flatten_output(args, value_map))
                continue

            meta = node.meta.get("tensor_meta")
            out_info = TensorInfo(
                shape=_shape_from_meta(meta),
                dtype=_normalize_dtype_from_meta(meta),
                name=node.name,
            )

            classification = self._classify(node, gm, value_map, tensor_map, out_info)
            if classification is None:
                continue
            if classification.get("skip"):
                notes.append(f"Skipped {node.name}: {classification.get('reason', 'no-op in inference mode')}.")
                if "alias_of" in classification and node.name not in value_map:
                    value_map[node.name] = value_map[classification["alias_of"]]
                continue

            kind = classification["kind"]
            input_values = classification["inputs"]
            attrs = classification.get("attrs", {})
            supported = classification.get("supported", True)
            reason = classification.get("reason")
            name = classification.get("name", node.name)

            # Infer shape when ShapeProp was unavailable.
            if out_info.shape is None:
                out_info.shape = self._infer_shape(kind, input_values, tensor_map, attrs)
            if out_info.dtype == "float32" and input_values:
                source_info = tensor_map.get(input_values[0])
                if source_info is not None:
                    out_info.dtype = source_info.dtype

            value = builder.add(
                kind=kind,
                inputs=input_values,
                out=out_info,
                name=name,
                attrs=attrs,
                source=node.name,
                supported=supported,
                reason=reason,
            )
            value_map[node.name] = value
            tensor_map[node.name] = out_info

        for value in output_values:
            builder.mark_output(value)
        if not builder.graph.outputs:
            notes.append("No graph outputs were identified; the model may return non-tensor values.")
        builder.graph.meta.update(
            {
                "model_class": gm.__class__.__name__,
                "params": {k: list(v) for k, v in {
                    str(n.target): _param_shape(gm, n.target)
                    for n in gm.graph.nodes
                    if n.op == "get_attr"
                }.items() if v},
            }
        )
        return builder.graph

    # ------------------------------------------------------------------ helpers

    def _flatten_output(self, value, value_map: dict[str, str]) -> list[str]:
        if isinstance(value, fx.Node):
            mapped = value_map.get(value.name)
            return [mapped] if mapped else []
        if isinstance(value, (tuple, list)):
            out = []
            for item in value:
                out.extend(self._flatten_output(item, value_map))
            return out
        if isinstance(value, dict):
            out = []
            for item in value.values():
                out.extend(self._flatten_output(item, value_map))
            return out
        return []

    def _inputs_for(self, node: fx.Node) -> list[str]:
        names = []

        def walk(arg):
            if isinstance(arg, fx.Node):
                names.append(arg.name)
            elif isinstance(arg, (tuple, list)):
                for item in arg:
                    walk(item)

        for arg in node.args:
            walk(arg)
        for arg in node.kwargs.values():
            walk(arg)
        return names

    def _classify(self, node, gm, value_map, tensor_map, out_info) -> dict | None:
        inputs = [value_map[n] for n in self._inputs_for(node) if n in value_map]
        raw_inputs = self._inputs_for(node)
        target_name = _callable_name(node.target) if node.op == "call_function" else str(node.target)
        short = target_name.split(".")[-1]

        if node.op == "call_method":
            method = str(node.target)
            if method in {"contiguous", "clone"}:
                source = raw_inputs[0] if raw_inputs else None
                return {"skip": True, "reason": f"{method}() is an identity for contiguous tensors", "alias_of": source}
            return {
                "kind": "unsupported",
                "inputs": inputs,
                "name": f"{method}()",
                "supported": False,
                "reason": f"Tensor method '{method}' is not lowered to a FABLE kernel; PyTorch fallback is required.",
            }

        if node.op == "call_module":
            module = gm.get_submodule(str(node.target))
            module_name = module.__class__.__name__
            if module_name in {"Dropout"}:
                source = raw_inputs[0] if raw_inputs else None
                return {"skip": True, "reason": "Dropout is identity in evaluation mode", "alias_of": source}
            if module_name == "Linear":
                weight = getattr(module, "weight", None)
                weight_shape = tuple(int(d) for d in weight.shape) if weight is not None else None
                prefix = str(node.target)
                return {
                    "kind": "linear",
                    "inputs": inputs,
                    "name": prefix,
                    "attrs": {
                        "in_features": int(module.in_features),
                        "out_features": int(module.out_features),
                        "bias": module.bias is not None,
                        "weight_shape": list(weight_shape) if weight_shape else None,
                        "weight_parameter": f"{prefix}.weight",
                        "bias_parameter": f"{prefix}.bias" if module.bias is not None else None,
                    },
                }
            if module_name in {"GELU", "ReLU", "SiLU", "Sigmoid", "Tanh"}:
                return {
                    "kind": "activation",
                    "inputs": inputs,
                    "name": module_name.lower(),
                    "attrs": {"function": module_name.lower()},
                }
            if module_name == "Softmax":
                return {
                    "kind": "softmax",
                    "inputs": inputs,
                    "name": "softmax",
                    "attrs": {"dim": getattr(module, "dim", -1)},
                }
            if module_name == "LayerNorm":
                normalized = getattr(module, "normalized_shape", None)
                return {
                    "kind": "layernorm",
                    "inputs": inputs,
                    "name": "layer_norm",
                    "attrs": {"normalized_shape": list(normalized) if normalized else None, "eps": getattr(module, "eps", 1e-5)},
                }
            if module_name == "Identity":
                source = raw_inputs[0] if raw_inputs else None
                return {"skip": True, "reason": "Identity module", "alias_of": source}
            return {
                "kind": "unsupported",
                "inputs": inputs,
                "name": module_name,
                "supported": False,
                "reason": f"Module '{module_name}' has no FABLE lowering.",
            }

        if short == "linear":
            weight_shape = None
            weight_target = None
            bias_target = None
            if len(node.args) > 1 and isinstance(node.args[1], fx.Node):
                weight_target = node.args[1].target if node.args[1].op == "get_attr" else None
                weight_shape = _param_shape(gm, node.args[1].target)
            if len(node.args) > 2 and isinstance(node.args[2], fx.Node):
                bias_target = node.args[2].target
            out_features = int(weight_shape[0]) if weight_shape else None
            in_features = int(weight_shape[1]) if weight_shape and len(weight_shape) > 1 else None
            bias = bias_target is not None
            return {
                "kind": "linear",
                "inputs": inputs,
                "name": "linear",
                "attrs": {
                    "in_features": in_features,
                    "out_features": out_features,
                    "bias": bias,
                    "weight_shape": list(weight_shape) if weight_shape else None,
                    "weight_parameter": str(weight_target) if weight_target else None,
                    "bias_parameter": str(bias_target) if bias_target else None,
                },
            }

        if short in {"matmul", "mm", "bmm"}:
            parameters = [
                str(arg.target)
                for arg in node.args
                if isinstance(arg, fx.Node) and arg.op == "get_attr"
            ]
            param_shapes = {}
            for name in parameters:
                shape = _param_shape(gm, name)
                if shape:
                    param_shapes[name] = list(shape)
            return {
                "kind": "matmul",
                "inputs": inputs,
                "name": short,
                "attrs": {"function": short, "parameters": parameters, "parameter_shapes": param_shapes},
            }

        if short in {"gelu", "relu", "silu", "sigmoid", "tanh", "gelu_"}:
            approximate = node.kwargs.get("approximate", "none")
            return {
                "kind": "activation",
                "inputs": inputs,
                "name": short.rstrip("_"),
                "attrs": {"function": short.rstrip("_"), "approximate": approximate},
            }

        if short in {"mul", "multiply"}:
            return {"kind": "multiply", "inputs": inputs, "name": "multiply"}

        if short in {"add"}:
            return {"kind": "add", "inputs": inputs, "name": "add"}

        if short == "softmax":
            return {
                "kind": "softmax",
                "inputs": inputs,
                "name": "softmax",
                "attrs": {"dim": node.kwargs.get("dim", -1)},
            }

        if short == "layer_norm":
            normalized = node.args[1] if len(node.args) > 1 else node.kwargs.get("normalized_shape")
            if isinstance(normalized, (tuple, list)):
                normalized = list(normalized)
            elif isinstance(normalized, int):
                normalized = [normalized]
            return {
                "kind": "layernorm",
                "inputs": inputs,
                "name": "layer_norm",
                "attrs": {"normalized_shape": normalized, "eps": node.kwargs.get("eps", 1e-5)},
            }

        if short == "dropout":
            source = raw_inputs[0] if raw_inputs else None
            return {"skip": True, "reason": "Dropout is identity in evaluation mode", "alias_of": source}

        return {
            "kind": "unsupported",
            "inputs": inputs,
            "name": short or target_name,
            "supported": False,
            "reason": f"Operation '{target_name}' has no FABLE lowering; it executes through PyTorch fallback.",
        }

    def _infer_shape(self, kind: str, inputs: list[str], tensor_map: dict[str, TensorInfo], attrs: dict):
        first = tensor_map.get(inputs[0]) if inputs else None
        if kind == "linear" and first and first.shape and attrs.get("out_features"):
            return linear_shape(first.shape, int(attrs["out_features"]))
        if kind in {"activation", "softmax", "layernorm", "multiply", "add"} and first:
            return first.shape
        if kind == "matmul" and len(inputs) >= 2:
            a = tensor_map.get(inputs[0])
            b = tensor_map.get(inputs[1])
            if a and b and a.shape and b.shape:
                return matmul_shape(a.shape, b.shape)
        return None


def capture_module(model: torch.nn.Module, example_inputs: tuple, device: str = "cpu") -> CaptureResult:
    """Capture helper used by the SDK, CLI and API.

    The model is temporarily moved to ``device`` for tracing only when it is
    already there; CPU tracing is used otherwise to avoid surprising VRAM use.
    """
    targets = []
    for tensor in example_inputs:
        if isinstance(tensor, torch.Tensor):
            if device.startswith("cuda") and is_cuda_available() and not tensor.is_cuda:
                targets.append(tensor.to(device))
            else:
                targets.append(tensor)
        else:
            targets.append(tensor)
    return FxCapturer().capture(model, tuple(targets))


def dtype_bytes(dtype: str) -> int:
    return DTYPE_BYTES.get(dtype, 4)
