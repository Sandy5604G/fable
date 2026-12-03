"""PyTorch reference implementations.

These are the correctness oracle and the fallback path. They are written in
plain PyTorch so that performance comparisons are against standard semantics.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

ACTIVATION_FUNCTIONS = {
    "gelu": lambda x: F.gelu(x, approximate="none"),
    "gelu_tanh": lambda x: F.gelu(x, approximate="tanh"),
    "relu": F.relu,
    "silu": F.silu,
    "sigmoid": torch.sigmoid,
    "tanh": torch.tanh,
    "none": lambda x: x,
}


def activation(x: torch.Tensor, kind: str = "gelu") -> torch.Tensor:
    fn = ACTIVATION_FUNCTIONS.get(kind)
    if fn is None:
        raise ValueError(f"Unsupported activation {kind!r}. Supported: {sorted(ACTIVATION_FUNCTIONS)}")
    return fn(x)


def gelu_mul(gate: torch.Tensor, up: torch.Tensor, kind: str = "gelu") -> torch.Tensor:
    return activation(gate, kind) * up


def swiglu(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    return F.silu(gate) * up


def matmul(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return torch.matmul(a, b)


def matmul_activation(a: torch.Tensor, b: torch.Tensor, kind: str = "gelu") -> torch.Tensor:
    return activation(torch.matmul(a, b), kind)


def mlp_forward(
    x: torch.Tensor,
    w1: torch.Tensor,
    b1: torch.Tensor | None,
    w2: torch.Tensor | None,
    b2: torch.Tensor | None,
    w3: torch.Tensor,
    b3: torch.Tensor | None,
    *,
    activation_kind: str = "gelu",
    gated: bool = False,
) -> torch.Tensor:
    """Reference MLP.

    gated=False:  act(x @ w1 + b1) @ w3 + b3
    gated=True :  (act(x @ w1 + b1) * (x @ w2 + b2)) @ w3 + b3
    """
    gate = torch.matmul(x, w1)
    if b1 is not None:
        gate = gate + b1
    gate = activation(gate, activation_kind)
    if gated:
        if w2 is None:
            raise ValueError("gated=True requires w2")
        up = torch.matmul(x, w2)
        if b2 is not None:
            up = up + b2
        hidden = gate * up
    else:
        hidden = gate
    out = torch.matmul(hidden, w3)
    if b3 is not None:
        out = out + b3
    return out


def softmax(x: torch.Tensor, dim: int = -1) -> torch.Tensor:
    return F.softmax(x, dim=dim)


def layer_norm(x: torch.Tensor, weight: torch.Tensor | None, bias: torch.Tensor | None, eps: float = 1e-5) -> torch.Tensor:
    return F.layer_norm(x, (x.shape[-1],), weight, bias, eps)
