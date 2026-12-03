import torch
import torch.nn.functional as F

# Example 1: Standard MatMul + Activation (1.2x - 1.5x speedup)
def forward_simple(x, w):
    return F.gelu(torch.matmul(x, w))

# Example 2: Llama / Mistral SwiGLU MLP Projection (2.5x - 4.0x speedup)
def forward_swiglu(x, w1, w2, w3):
    gate = torch.matmul(x, w1)
    up = torch.matmul(x, w2)
    gate = F.silu(gate)
    return torch.matmul(gate * up, w3)

# Example 3: Deep Multi-Layer Fused Transformer Block (5.0x - 7.0x peak speedup)
def forward_transformer(x, w1, w2, w3, w4):
    y = torch.matmul(x, w1)
    y = F.gelu(y)
    y = torch.matmul(y, w2)
    y = F.softmax(y, dim=-1)
    y = torch.matmul(y, w3)
    y = F.gelu(y)
    y = torch.matmul(y, w4)
    return F.layer_norm(y, y.shape[-1:])
