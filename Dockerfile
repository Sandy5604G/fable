ARG CUDA_IMAGE=nvidia/cuda:12.4.1-runtime-ubuntu22.04
ARG TORCH_INDEX=https://download.pytorch.org/whl/cu124
FROM ${CUDA_IMAGE}

ARG TORCH_INDEX

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    FABLE_DEPLOYMENT=container \
    FABLE_HOST=0.0.0.0 \
    FABLE_PORT=8000

RUN apt-get update && apt-get install -y --no-install-recommends \
        python3.11 python3.11-venv python3.11-dev python3-pip \
        build-essential nodejs npm curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY pyproject.toml requirements.txt ./
RUN python3.11 -m pip install --no-cache-dir --upgrade pip \
    && python3.11 -m pip install --no-cache-dir torch --index-url ${TORCH_INDEX} \
    && python3.11 -m pip install --no-cache-dir \
        fastapi uvicorn pydantic psutil triton transformers accelerate

COPY . .
RUN python3.11 -m pip install --no-cache-dir --no-deps -e . \
    && cd frontend && npm install && npm run build

RUN mkdir -p cache data reports

EXPOSE 8000
CMD ["python3.11", "server.py"]
