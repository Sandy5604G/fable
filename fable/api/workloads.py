"""Concrete workloads for the Kernel Lab and template endpoints.

Everything here creates tensors and closures that call the real Triton kernels
and the PyTorch reference implementations. No result is precomputed.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import torch
import torch.nn as nn

from fable.api.schemas import LabWorkload, TemplateWorkload
from fable.capture.templates import TEMPLATES, build_template, example_input_for
from fable.core.device import resolve_device
from fable.core.errors import FableError
from fable.kernels import reference
from fable.kernels.triton_ops import (
    KernelConfig,
    run_activation,
    run_fused_mlp,
    run_gated_elementwise,
    run_layernorm,
    run_matmul,
    run_softmax,
)

_DTYPE = {"float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16}


@dataclass
class LabRuntime:
    kernel: str
    device: str
    dtype: str
    dims: dict
    config: dict | None
    run: Callable[..., torch.Tensor]
    reference: Callable[[], torch.Tensor]
    tensors: list[torch.Tensor] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    allocated_bytes: int = 0

    def cleanup(self) -> None:
        self.tensors.clear()
        if self.device.startswith("cuda"):
            torch.cuda.empty_cache()


def _config_from_dict(payload: dict | None) -> KernelConfig | None:
    if not payload:
        return None
    allowed = set(KernelConfig().as_dict())
    unknown = set(payload) - allowed
    if unknown:
        raise FableError(f"Unknown kernel configuration keys: {sorted(unknown)}. Allowed: {sorted(allowed)}")
    try:
        return KernelConfig(**{k: int(v) for k, v in payload.items()})
    except (TypeError, ValueError) as exc:
        raise FableError(f"Invalid kernel configuration: {exc}") from exc


def build_lab_runtime(workload: LabWorkload) -> LabRuntime:
    device = resolve_device(workload.device)
    if not device.startswith("cuda"):
        raise FableError(
            "The Kernel Lab executes Triton kernels and requires CUDA. "
            "Use the analysis endpoints for CPU-only inspection."
        )
    torch.manual_seed(workload.seed)
    dtype = _DTYPE[workload.dtype]
    m, k, h, n = workload.M, workload.K, workload.H, workload.N
    config = _config_from_dict(workload.config)
    cfg_dict = config.as_dict() if config else None
    notes: list[str] = []
    tensors: list[torch.Tensor] = []

    def make(*shape: int, scale: float = 0.05) -> torch.Tensor:
        tensor = torch.randn(*shape, device=device, dtype=dtype) * scale
        tensors.append(tensor)
        return tensor

    if workload.kernel == "fused_mlp":
        x = make(m, k)
        w1 = make(k, h)
        w3 = make(h, n)
        b1 = make(h)
        b3 = make(n)
        w2 = make(k, h) if workload.gated else None
        b2 = make(h) if workload.gated else None
        run = lambda cfg=None: run_fused_mlp(
            x, w1, b1, w2, b2, w3, b3, activation=workload.activation, gated=workload.gated, config=cfg or config
        )
        reference_fn = lambda: reference.mlp_forward(
            x, w1, b1, w2, b2, w3, b3, activation_kind=workload.activation, gated=workload.gated
        )
        dims = {"M": m, "K": k, "H": h, "N": n}
        if workload.gated:
            notes.append("Gated MLP: gate and up projections share the input tensor.")
    elif workload.kernel in {"matmul", "matmul_gelu"}:
        a = make(m, k)
        b = make(k, n)
        act = workload.activation if workload.kernel == "matmul_gelu" else None
        run = lambda cfg=None: run_matmul(a, b, activation=act, config=cfg or config)
        reference_fn = lambda: reference.matmul_activation(a, b, kind=act or "gelu") if act else reference.matmul(a, b)
        dims = {"M": m, "K": k, "N": n}
        if act:
            notes.append(f"Activation '{act}' is fused into the GEMM epilogue.")
    elif workload.kernel == "activation":
        x = make(m, n)
        run = lambda: run_activation(x, workload.activation)
        reference_fn = lambda: reference.activation(x, workload.activation)
        dims = {"M": m, "N": n}
    elif workload.kernel == "gated_elementwise":
        gate = make(m, n)
        up = make(m, n)
        run = lambda: run_gated_elementwise(gate, up, activation=workload.activation)
        reference_fn = lambda: reference.gelu_mul(gate, up, kind=workload.activation)
        dims = {"M": m, "N": n}
    elif workload.kernel == "softmax":
        x = make(m, n)
        run = lambda: run_softmax(x, dim=-1)
        reference_fn = lambda: reference.softmax(x, dim=-1)
        dims = {"M": m, "N": n}
    elif workload.kernel == "layernorm":
        x = make(m, n)
        weight = make(n, scale=1.0)
        bias = make(n)
        run = lambda: run_layernorm(x, weight, bias)
        reference_fn = lambda: reference.layer_norm(x, weight, bias)
        dims = {"M": m, "N": n}
    else:  # pragma: no cover - Literal prevents this
        raise FableError(f"Unsupported lab kernel {workload.kernel!r}")

    allocated = sum(t.numel() * t.element_size() for t in tensors)
    return LabRuntime(
        kernel=workload.kernel,
        device=device,
        dtype=workload.dtype,
        dims=dims,
        config=cfg_dict,
        run=run,
        reference=reference_fn,
        tensors=tensors,
        notes=notes,
        allocated_bytes=allocated,
    )


def build_template_model(workload: TemplateWorkload):
    if workload.template not in TEMPLATES:
        raise FableError(f"Unknown template {workload.template!r}. Available: {sorted(TEMPLATES)}")
    device = resolve_device(workload.device)
    model = build_template(workload.template, **workload.dims)
    model = model.to(device=device, dtype=_DTYPE[workload.dtype])
    x = example_input_for(workload.template, batch=workload.batch, seq=workload.seq, **workload.dims)
    x = x.to(device=device, dtype=_DTYPE[workload.dtype])
    return model, x, device


_SOURCE_NAMESPACE = "fable_user_source"


def build_source_model(source: str, batch: int, dtype: str):
    """Execute pasted source on this machine and return (model, example inputs).

    Only reached when the caller sets ``confirm_execute``: the code runs with
    the server's privileges. The source must define an ``nn.Module`` subclass
    (or name one with ``FABLE_MODEL``) constructible with no arguments, plus
    ``fable_example_inputs(batch)`` returning the tensors to trace.
    """
    namespace: dict = {"__name__": _SOURCE_NAMESPACE}
    try:
        exec(compile(source, "<pasted-source>", "exec"), namespace)
    except SyntaxError as exc:
        raise FableError(f"Pasted source has a syntax error: {exc.msg} (line {exc.lineno})") from exc
    except Exception as exc:
        raise FableError(f"Pasted source failed while loading: {type(exc).__name__}: {exc}") from exc

    declared = namespace.get("FABLE_MODEL")
    if isinstance(declared, str):
        model_class = namespace.get(declared)
        if not (isinstance(model_class, type) and issubclass(model_class, nn.Module)):
            raise FableError(f"FABLE_MODEL={declared!r} does not name an nn.Module class in the pasted source.")
    else:
        candidates = [
            obj
            for obj in namespace.values()
            if isinstance(obj, type)
            and issubclass(obj, nn.Module)
            and getattr(obj, "__module__", None) == _SOURCE_NAMESPACE
        ]
        if not candidates:
            raise FableError(
                "No nn.Module subclass was defined in the pasted source. "
                "Define one class, or set FABLE_MODEL = '<ClassName>'."
            )
        if len(candidates) > 1:
            names = sorted(cls.__name__ for cls in candidates)
            raise FableError(
                f"Several nn.Module subclasses were defined ({', '.join(names)}). "
                "Set FABLE_MODEL = '<ClassName>' to choose the one to optimize."
            )
        model_class = candidates[0]

    try:
        model = model_class()
    except Exception as exc:
        raise FableError(
            f"{model_class.__name__}() failed: {type(exc).__name__}: {exc}. "
            "The class must be constructible with no arguments."
        ) from exc

    factory = namespace.get("fable_example_inputs")
    if not callable(factory):
        raise FableError(
            "Pasted source must define fable_example_inputs(batch) returning the input tensors, "
            "for example: def fable_example_inputs(batch): return (torch.randn(batch, 1024),)"
        )
    try:
        produced = factory(batch)
    except Exception as exc:
        raise FableError(f"fable_example_inputs({batch}) failed: {type(exc).__name__}: {exc}") from exc
    if isinstance(produced, torch.Tensor):
        produced = (produced,)
    if not isinstance(produced, (tuple, list)) or not produced or not all(
        isinstance(item, torch.Tensor) for item in produced
    ):
        raise FableError("fable_example_inputs(batch) must return a non-empty tuple or list of torch tensors.")

    target = _DTYPE[dtype]
    inputs = tuple(item.to(dtype=target) if item.is_floating_point() else item for item in produced)
    return model, inputs


def template_spec(template: TemplateWorkload | str) -> dict:
    key = template.template if isinstance(template, TemplateWorkload) else template
    spec = TEMPLATES.get(key)
    if spec is None:
        raise FableError(f"Unknown template {key!r}")
    return {
        "key": spec.key,
        "label": spec.label,
        "description": spec.description,
        "dims": spec.dims,
        "source": spec.source,
    }
