# 🚀 FABLE User Guide

## What is FABLE?

FABLE is an autonomous GPU kernel optimization engine that:
1. Reads your PyTorch model code
2. Generates optimized Triton kernels
3. Validates correctness
4. Deploys to production (vLLM, PyTorch, etc.)

## How to Use FABLE

### 1. CLI Mode (For Developers)

```bash
# Optimize a PyTorch model
fable optimize --model my_model.py --gpu H100

# Deploy to vLLM
fable deploy-vllm --model meta-llama/Llama-3.1-8B --gpu H100 --all
```

### 2. Python API (For Researchers)

```python
from fable import FableOptimizer

optimizer = FableOptimizer()
kernel = optimizer.optimize(
    model=my_model,
    target_gpu='H100'
)
```

### 3. Web UI (For Everyone)

```bash
fable web --port 8501
```

Then open: http://localhost:8501

## What Input Does the User Give?

| Interface | Input |
|-----------|-------|
| **CLI** | Model file path, GPU type, iterations |
| **Python API** | PyTorch model object, optimization settings |
| **Web UI** | PyTorch code in text area, settings sliders |

## What Output Does the User Get?

| Output | Description |
|--------|-------------|
| **Optimized Kernel** | Triton/CUDA kernel code |
| **Speedup Metrics** | Runtime comparison vs PyTorch |
| **Validation Report** | Correctness verification |
| **Deployment Status** | vLLM integration status |

## Example Interaction

```bash
$ fable deploy-vllm --model meta-llama/Llama-3.1-8B --gpu H100 --all

🚀 FABLE: Deploying to vLLM for meta-llama/Llama-3.1-8B
📊 Target GPU: H100

🔧 Optimizing attention for meta-llama/Llama-3.1-8B on H100
✅ Kernel validation passed

🔧 Optimizing MLP for meta-llama/Llama-3.1-8B
✅ MLP kernel validation passed

🚀 Deploying 2 optimized kernels to vLLM
  ✅ attention: 2456 chars
  ✅ mlp: 1876 chars

✅ Deployment complete! 2 kernels deployed.

Speedup: 2.7x faster!
```
