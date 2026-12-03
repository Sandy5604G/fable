"""Pydantic request/response schemas for the FABLE API.

Validation happens at the boundary: dimensions are bounded before any tensor is
allocated. User source is *analysed* (AST) unless the caller explicitly opts
into execution with ``confirm_execute``.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, field_validator, model_validator

from fable.config import settings

DTYPES = ("float32", "float16", "bfloat16")
STRATEGIES = ("grid", "random", "bayes", "evolutionary", "grpo")
LAB_KERNELS = ("fused_mlp", "matmul", "matmul_gelu", "activation", "gated_elementwise", "softmax", "layernorm")


def _check_dim(value: int | None, limit: int, name: str) -> int | None:
    if value is None:
        return None
    if value < 1:
        raise ValueError(f"{name} must be >= 1")
    if value > limit:
        raise ValueError(f"{name}={value} exceeds the configured limit ({limit}). Set FABLE_MAX_{name.upper()} to raise it.")
    return value


class TemplateWorkload(BaseModel):
    template: str = "gelu_mlp"
    dims: dict[str, int] = Field(default_factory=dict)
    batch: int = Field(default=8, ge=1, le=settings.api_max_batch)
    seq: int | None = Field(default=None, ge=1, le=settings.api_max_seq)
    dtype: Literal["float32", "float16", "bfloat16"] = "float32"
    device: str = "auto"

    @field_validator("dims")
    @classmethod
    def _dims_bounds(cls, value: dict[str, int]) -> dict[str, int]:
        for key, dim in value.items():
            _check_dim(int(dim), settings.api_max_benchmark_k, key)
        return value


class LabWorkload(BaseModel):
    kernel: Literal[
        "fused_mlp", "matmul", "matmul_gelu", "activation", "gated_elementwise", "softmax", "layernorm"
    ] = "fused_mlp"
    M: int = Field(default=512, ge=1, le=settings.api_max_benchmark_m)
    K: int = Field(default=1024, ge=1, le=settings.api_max_benchmark_k)
    H: int = Field(default=2048, ge=1, le=settings.api_max_benchmark_h)
    N: int = Field(default=1024, ge=1, le=settings.api_max_benchmark_n)
    dtype: Literal["float32", "float16", "bfloat16"] = "float32"
    activation: str = "gelu"
    gated: bool = False
    config: dict | None = None
    device: str = "auto"
    warmup: int = Field(default=10, ge=0, le=100)
    reps: int = Field(default=30, ge=1, le=500)
    seed: int = 0

    @model_validator(mode="after")
    def _memory_guard(self) -> "LabWorkload":
        bytes_per = {"float32": 4, "float16": 2, "bfloat16": 2}[self.dtype]
        if self.kernel == "fused_mlp":
            elements = self.M * self.K + self.K * self.H * (2 if self.gated else 1) + self.H * self.N + self.M * self.N
        elif self.kernel in {"matmul", "matmul_gelu"}:
            elements = self.M * self.K + self.K * self.N + self.M * self.N
        elif self.kernel in {"activation", "gated_elementwise", "softmax", "layernorm"}:
            elements = 3 * self.M * self.N
        else:  # pragma: no cover - Literal prevents this
            elements = 3 * self.M * self.N
        if elements * bytes_per > settings.api_max_workload_bytes:
            limit_mib = settings.api_max_workload_bytes / 2**20
            raise ValueError(
                f"Requested workload would allocate more than the configured per-request limit of "
                f"{limit_mib:.0f} MiB. Set FABLE_MAX_WORKLOAD_BYTES to raise it."
            )
        return self


class AnalyzeRequest(BaseModel):
    template: TemplateWorkload | None = None
    source: str | None = Field(default=None, max_length=settings.api_max_source_chars)
    file_path: str | None = None

    @model_validator(mode="after")
    def _one_of(self) -> "AnalyzeRequest":
        provided = [item for item in (self.template, self.source, self.file_path) if item is not None]
        if len(provided) != 1:
            raise ValueError("Provide exactly one of: template workload, source text, or file_path.")
        return self


class OptimizeRequest(BaseModel):
    template: TemplateWorkload
    strategy: Literal["grid", "random", "bayes", "evolutionary", "grpo"] = "grid"
    max_candidates: int = Field(default=12, ge=1, le=128)
    warmup: int = Field(default=10, ge=0, le=200)
    reps: int = Field(default=30, ge=1, le=500)
    autotune: bool = True
    benchmark: bool = True
    verify: bool = True
    background: bool = False
    persist: bool = True


class SourceOptimizeRequest(BaseModel):
    source: str = Field(min_length=1, max_length=settings.api_max_source_chars)
    batch: int = Field(default=8, ge=1, le=settings.api_max_batch)
    dtype: Literal["float32", "float16", "bfloat16"] = "float32"
    strategy: Literal["grid", "random", "bayes", "evolutionary", "grpo"] = "grid"
    max_candidates: int = Field(default=12, ge=1, le=128)
    warmup: int = Field(default=10, ge=0, le=200)
    reps: int = Field(default=30, ge=1, le=500)
    autotune: bool = True
    benchmark: bool = True
    verify: bool = True
    persist: bool = True
    confirm_execute: bool = False


class AutotuneRequest(BaseModel):
    workload: LabWorkload
    strategy: Literal["grid", "random", "bayes", "evolutionary", "grpo"] = "grid"
    max_candidates: int = Field(default=12, ge=1, le=128)
    seed: int = 0


class BenchmarkRequest(BaseModel):
    workload: LabWorkload
    include_baseline: bool = True


class ExecuteRequest(BaseModel):
    workload: LabWorkload


class VerifyRequest(BaseModel):
    workload: LabWorkload
    rtol: float | None = Field(default=None, gt=0)
    atol: float | None = Field(default=None, gt=0)


class MemoryRequest(BaseModel):
    template: TemplateWorkload


class ProfilerRequest(BaseModel):
    kernel: Literal["fused_mlp", "matmul_gelu", "matmul"] = "matmul_gelu"
    dtype: Literal["float32", "float16", "bfloat16"] = "float32"
    activation: str = "gelu"
    gated: bool = False
    m_values: list[int] = Field(default_factory=lambda: [1, 8, 32, 128, 512, 1024])
    max_k: int = Field(default=4096, ge=64, le=settings.api_max_benchmark_k)
    max_n: int = Field(default=4096, ge=64, le=settings.api_max_benchmark_n)
    k_steps: int = Field(default=4, ge=1, le=8)
    n_steps: int = Field(default=4, ge=1, le=8)
    reps: int = Field(default=15, ge=1, le=100)
    device: str = "auto"

    @field_validator("m_values")
    @classmethod
    def _m_bounds(cls, value: list[int]) -> list[int]:
        if not value:
            raise ValueError("m_values must not be empty")
        for m in value:
            _check_dim(m, settings.api_max_benchmark_m, "M")
        return value


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=4000)
    context: dict | None = None


class ExportRequest(BaseModel):
    template: TemplateWorkload
    strategy: Literal["grid", "random", "bayes", "evolutionary", "grpo"] = "grid"
    max_candidates: int = Field(default=6, ge=1, le=32)


class InferenceLoadRequest(BaseModel):
    model_id: str | None = None
    dtype: Literal["float32", "float16", "bfloat16"] = "float16"
    max_new_tokens: int = Field(default=128, ge=1, le=1024)


class InferenceRequest(BaseModel):
    prompt: str = Field(min_length=1, max_length=8000)
    max_new_tokens: int = Field(default=128, ge=1, le=512)
    temperature: float = Field(default=0.7, ge=0.0, le=2.0)
    top_p: float = Field(default=0.9, gt=0.0, le=1.0)
    stream: bool = True
