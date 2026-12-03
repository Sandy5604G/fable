"""Reference model templates used for analysis demos, tests and benchmarks.

Every template is a plain ``torch.nn.Module``. They are intentionally small and
representative of Transformer MLP structures so that capture, pattern matching
and kernel execution can be exercised on real PyTorch semantics.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


class GeluMLP(nn.Module):
    """Linear -> GELU -> Linear (the primary FABLE fusion target)."""

    def __init__(self, in_dim: int = 1024, hidden: int = 2048, out_dim: int = 1024, bias: bool = True):
        super().__init__()
        self.fc1 = nn.Linear(in_dim, hidden, bias=bias)
        self.fc2 = nn.Linear(hidden, out_dim, bias=bias)

    def forward(self, x):
        x = self.fc1(x)
        x = F.gelu(x)
        x = self.fc2(x)
        return x


class ReluMLP(nn.Module):
    def __init__(self, in_dim: int = 1024, hidden: int = 2048, out_dim: int = 1024):
        super().__init__()
        self.fc1 = nn.Linear(in_dim, hidden)
        self.fc2 = nn.Linear(hidden, out_dim)

    def forward(self, x):
        x = self.fc1(x)
        x = F.relu(x)
        x = self.fc2(x)
        return x


class SwiGLUMLP(nn.Module):
    """Llama/Qwen-style gated MLP: down(silu(gate(x)) * up(x))."""

    def __init__(self, in_dim: int = 1024, hidden: int = 2816, out_dim: int = 1024):
        super().__init__()
        self.gate_proj = nn.Linear(in_dim, hidden, bias=False)
        self.up_proj = nn.Linear(in_dim, hidden, bias=False)
        self.down_proj = nn.Linear(hidden, out_dim, bias=False)

    def forward(self, x):
        gate = F.silu(self.gate_proj(x))
        up = self.up_proj(x)
        return self.down_proj(gate * up)


class GeluGatedMLP(nn.Module):
    """GEGLU variant: down(gelu(gate(x)) * up(x))."""

    def __init__(self, in_dim: int = 1024, hidden: int = 2048, out_dim: int = 1024):
        super().__init__()
        self.gate_proj = nn.Linear(in_dim, hidden, bias=False)
        self.up_proj = nn.Linear(in_dim, hidden, bias=False)
        self.down_proj = nn.Linear(hidden, out_dim, bias=False)

    def forward(self, x):
        gate = F.gelu(self.gate_proj(x))
        up = self.up_proj(x)
        return self.down_proj(gate * up)


class NormedResidualMLP(nn.Module):
    """LayerNorm -> MLP -> residual add (contains fusable and non-fusable parts)."""

    def __init__(self, dim: int = 512, hidden: int = 1024):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.fc1 = nn.Linear(dim, hidden)
        self.fc2 = nn.Linear(hidden, dim)

    def forward(self, x):
        residual = x
        x = self.norm(x)
        x = self.fc1(x)
        x = F.gelu(x)
        x = self.fc2(x)
        return x + residual


class AttentionBlock(nn.Module):
    """Single-head attention; deliberately includes ops FABLE does not lower yet.

    Used to demonstrate honest unsupported-op reporting and partial optimization.
    """

    def __init__(self, dim: int = 256):
        super().__init__()
        self.qkv = nn.Linear(dim, dim * 3)
        self.proj = nn.Linear(dim, dim)
        self.scale = dim**-0.5

    def forward(self, x):
        qkv = self.qkv(x)
        q, k, v = qkv.chunk(3, dim=-1)
        scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale
        weights = F.softmax(scores, dim=-1)
        context = torch.matmul(weights, v)
        return self.proj(context)


class MatmulGelu(nn.Module):
    """Weight-free matmul + GELU, exercised by the profiling tools."""

    def __init__(self, in_dim: int = 1024, out_dim: int = 1024):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(in_dim, out_dim) * 0.02)

    def forward(self, x):
        return F.gelu(torch.matmul(x, self.weight))


@dataclass(frozen=True)
class TemplateSpec:
    key: str
    label: str
    description: str
    build: object  # callable(**dims) -> nn.Module
    dims: dict
    source: str


_TEMPLATE_SOURCES = {
    "gelu_mlp": '''import torch
import torch.nn as nn
import torch.nn.functional as F

class GeluMLP(nn.Module):
    def __init__(self, in_dim=1024, hidden=2048, out_dim=1024):
        super().__init__()
        self.fc1 = nn.Linear(in_dim, hidden)
        self.fc2 = nn.Linear(hidden, out_dim)

    def forward(self, x):
        x = self.fc1(x)
        x = F.gelu(x)
        x = self.fc2(x)
        return x
''',
    "swiglu_mlp": '''import torch
import torch.nn as nn
import torch.nn.functional as F

class SwiGLUMLP(nn.Module):
    def __init__(self, in_dim=1024, hidden=2816, out_dim=1024):
        super().__init__()
        self.gate_proj = nn.Linear(in_dim, hidden, bias=False)
        self.up_proj = nn.Linear(in_dim, hidden, bias=False)
        self.down_proj = nn.Linear(hidden, out_dim, bias=False)

    def forward(self, x):
        gate = F.silu(self.gate_proj(x))
        up = self.up_proj(x)
        return self.down_proj(gate * up)
''',
    "normed_residual": '''import torch
import torch.nn as nn
import torch.nn.functional as F

class NormedResidualMLP(nn.Module):
    def __init__(self, dim=512, hidden=1024):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.fc1 = nn.Linear(dim, hidden)
        self.fc2 = nn.Linear(hidden, dim)

    def forward(self, x):
        residual = x
        x = self.norm(x)
        x = self.fc1(x)
        x = F.gelu(x)
        x = self.fc2(x)
        return x + residual
''',
    "attention_block": '''import torch
import torch.nn as nn
import torch.nn.functional as F

class AttentionBlock(nn.Module):
    def __init__(self, dim=256):
        super().__init__()
        self.qkv = nn.Linear(dim, dim * 3)
        self.proj = nn.Linear(dim, dim)
        self.scale = dim ** -0.5

    def forward(self, x):
        qkv = self.qkv(x)
        q, k, v = qkv.chunk(3, dim=-1)
        scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale
        weights = F.softmax(scores, dim=-1)
        context = torch.matmul(weights, v)
        return self.proj(context)
''',
}


def _gelu_mlp(**dims):
    return GeluMLP(**dims)


def _relu_mlp(**dims):
    dims.pop("out_dim", None)
    return ReluMLP(**dims)


def _swiglu(**dims):
    return SwiGLUMLP(**dims)


def _geglu(**dims):
    return GeluGatedMLP(**dims)


def _normed(**dims):
    dims.pop("out_dim", None)
    return NormedResidualMLP(**dims)


def _attention(**dims):
    dims.pop("out_dim", None)
    return AttentionBlock(**dims)


def _matmul_gelu(**dims):
    return MatmulGelu(**dims)


TEMPLATES: dict[str, TemplateSpec] = {
    "gelu_mlp": TemplateSpec(
        "gelu_mlp",
        "GELU MLP",
        "Linear -> GELU -> Linear. Fully fusable into one Triton kernel.",
        _gelu_mlp,
        {"in_dim": 1024, "hidden": 2048, "out_dim": 1024},
        _TEMPLATE_SOURCES["gelu_mlp"],
    ),
    "relu_mlp": TemplateSpec(
        "relu_mlp",
        "ReLU MLP",
        "Linear -> ReLU -> Linear.",
        _relu_mlp,
        {"in_dim": 1024, "hidden": 2048},
        _TEMPLATE_SOURCES["gelu_mlp"].replace("F.gelu", "F.relu").replace("GeluMLP", "ReluMLP"),
    ),
    "swiglu_mlp": TemplateSpec(
        "swiglu_mlp",
        "SwiGLU MLP",
        "Llama/Qwen-style gated MLP with SiLU gating; fully fusable.",
        _swiglu,
        {"in_dim": 1024, "hidden": 2816, "out_dim": 1024},
        _TEMPLATE_SOURCES["swiglu_mlp"],
    ),
    "geglu_mlp": TemplateSpec(
        "geglu_mlp",
        "GEGLU MLP",
        "GELU-gated MLP variant.",
        _geglu,
        {"in_dim": 1024, "hidden": 2048, "out_dim": 1024},
        _TEMPLATE_SOURCES["swiglu_mlp"].replace("F.silu", "F.gelu").replace("SwiGLUMLP", "GeluGatedMLP"),
    ),
    "normed_residual": TemplateSpec(
        "normed_residual",
        "LayerNorm + Residual MLP",
        "Contains a non-fusable residual path and a fusable MLP core.",
        _normed,
        {"dim": 512, "hidden": 1024},
        _TEMPLATE_SOURCES["normed_residual"],
    ),
    "attention_block": TemplateSpec(
        "attention_block",
        "Attention Block",
        "Attention with ops FABLE does not lower yet; demonstrates partial support.",
        _attention,
        {"dim": 256},
        _TEMPLATE_SOURCES["attention_block"],
    ),
    "matmul_gelu": TemplateSpec(
        "matmul_gelu",
        "MatMul + GELU",
        "Single fused matmul and activation, useful for the M/K/N profiler.",
        _matmul_gelu,
        {"in_dim": 1024, "out_dim": 1024},
        _TEMPLATE_SOURCES["gelu_mlp"].replace("GeluMLP", "MatmulGelu"),
    ),
}


def build_template(key: str, **dims) -> nn.Module:
    spec = TEMPLATES.get(key)
    if spec is None:
        raise KeyError(f"Unknown template {key!r}. Available: {sorted(TEMPLATES)}")
    merged = {**spec.dims, **{k: v for k, v in dims.items() if v is not None}}
    return spec.build(**merged)


def example_input_for(key: str, batch: int = 8, seq: int | None = None, **dims) -> torch.Tensor:
    spec = TEMPLATES.get(key)
    if spec is None:
        raise KeyError(f"Unknown template {key!r}")
    merged = {**spec.dims, **{k: v for k, v in dims.items() if v is not None}}
    in_dim = int(merged.get("in_dim") or merged.get("dim"))
    if seq:
        return torch.randn(batch, seq, in_dim)
    return torch.randn(batch, in_dim)


def template_catalog() -> list[dict]:
    return [
        {
            "key": spec.key,
            "label": spec.label,
            "description": spec.description,
            "dims": spec.dims,
            "source": spec.source,
        }
        for spec in TEMPLATES.values()
    ]
