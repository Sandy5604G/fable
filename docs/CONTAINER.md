# Container Deployment

FABLE is a regular Python service. The image below installs the runtime and
builds the dashboard; no GPU model, memory size or CUDA version is baked in.
Everything is probed when the container starts, from the machine it runs on.

## What the container needs

| Need | Why |
| --- | --- |
| CUDA-enabled PyTorch wheel | Determines the CUDA runtime FABLE reports. |
| Triton (`triton` on Linux) | Required for the `triton_cuda` strategy. |
| NVIDIA Container Toolkit + `--gpus` | Only way a container sees host GPUs. |
| Writable `cache/` and `data/` | Autotune cache and experiment database. |
| Built `frontend/dist` | Dashboard assets served by FastAPI. |

A CPU-only image is a supported configuration. It will report
`cpu_reference` execution and no CUDA devices, which is accurate for that
container — see [CPU_ONLY.md](CPU_ONLY.md).

## Dockerfile (CUDA)

The base image and PyTorch wheel index are build arguments, not claims about
your host. Pick the combination your driver supports; the container probes and
reports whatever it actually finds.

```dockerfile
ARG CUDA_IMAGE=nvidia/cuda:12.8.1-runtime-ubuntu22.04
ARG TORCH_INDEX=https://download.pytorch.org/whl/cu128
FROM ${CUDA_IMAGE}

ARG TORCH_INDEX

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    FABLE_DEPLOYMENT=container \
    FABLE_HOST=0.0.0.0 \
    FABLE_PORT=8000

RUN apt-get update && apt-get install -y --no-install-recommends \
        python3.11 python3.11-venv python3-pip nodejs npm curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt setup.py ./
RUN python3.11 -m pip install --no-cache-dir --upgrade pip \
    && python3.11 -m pip install --no-cache-dir \
        torch --index-url ${TORCH_INDEX} \
    && python3.11 -m pip install --no-cache-dir \
        fastapi uvicorn pydantic psutil triton

COPY . .
RUN python3.11 -m pip install --no-cache-dir -e . \
    && cd frontend && npm install && npm run build

RUN mkdir -p cache data reports

EXPOSE 8000
CMD ["python3.11", "server.py"]
```

Notes:

* `nvidia/cuda:*-runtime` is enough because PyTorch ships its own kernel
  libraries; a `-devel` image is only needed if you build custom extensions.
* Do not copy a `venv/` from the host into the image.
* The image build must not need a GPU. Probing happens at runtime.

## Build and run

```bash
docker build -t fable:cuda .

docker run --rm --gpus all -p 8000:8000 \
  -v "$(pwd)/cache:/app/cache" \
  -v "$(pwd)/data:/app/data" \
  fable:cuda
```

Without the toolkit, `--gpus all` fails and the container has no devices. In
that case FABLE will honestly report zero CUDA devices; it will not invent one.

Verify from inside or outside the container:

```bash
curl http://127.0.0.1:8000/api/v1/system/environment
curl http://127.0.0.1:8000/api/v1/system/capabilities
```

`deployment.mode` should read `container`, and `deployment.execution_host`
stays `backend` — hardware information always describes the machine running
the API, never the browser that displays it.

## CPU-only image

Same recipe, replace the base image with `python:3.11-slim`, install the CPU
PyTorch wheel (`https://download.pytorch.org/whl/cpu`), omit Triton and drop
`--gpus all`. The dashboard will show reference execution and Triton
unavailable, which is the correct description of that container.

## Kubernetes

Set `FABLE_DEPLOYMENT=container` (or `remote`) explicitly. Detection also sees
`KUBERNETES_SERVICE_HOST` and `/.dockerenv`, but the explicit variable makes
the label stable across platforms.

Example GPU node resources and probes:

```yaml
containers:
  - name: fable
    image: fable:cuda
    env:
      - name: FABLE_DEPLOYMENT
        value: "container"
      - name: FABLE_HOST
        value: "0.0.0.0"
    resources:
      limits:
        nvidia.com/gpu: 1
    readinessProbe:
      httpGet:
        path: /api/health
        port: 8000
    volumeMounts:
      - name: fable-data
        mountPath: /app/data
```

Readiness on `/api/health` is safe: it returns device and capability status,
and does not execute a kernel.

## Authentication

FABLE ships no user authentication. A container exposed beyond a trusted
network must sit behind an authenticating proxy or an ingress policy. Do not
publish port 8000 directly to the internet.

## Storage and state

* `data/` — SQLite experiment store. Mount it to keep history across restarts.
* `cache/` — autotune cache. It is keyed by a device fingerprint (device,
  driver, Triton, torch, CUDA/HIP builds), so a new image or driver change
  invalidates stale entries instead of reusing them.
* `reports/` — exported reports.

## Limitations

* Multi-container GPU sharing depends on the container runtime. FABLE reports
  the free memory it can query and refuses workloads above the safety fraction
  (default 0.85) rather than assuming exclusive access.
* WSL2 GPU passthrough works when the Windows driver and toolkit are correct,
  but was not exercised in this repository's test runs.
