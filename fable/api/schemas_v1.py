"""Pydantic response models for the hardware-aware ``/api/v1`` surface.

The models validate the fields clients rely on and allow extra keys so that a
newer backend can expose additional probed values without breaking older
dashboards. Values that could not be probed are ``None``, never invented.
"""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field


class DeviceOut(BaseModel):
    model_config = ConfigDict(extra="allow")

    device_id: str
    device_type: str
    status: str
    name: str | None = None
    vendor: str | None = None
    architecture: str | None = None
    compute_capability: str | None = None
    total_memory_bytes: int | None = None
    free_memory_bytes: int | None = None
    multiprocessor_count: int | None = None
    shared_memory_per_block: int | None = None
    shared_memory_per_block_optin: int | None = None
    supported_precisions: list[str] = Field(default_factory=list)
    triton_status: str | None = None
    notes: list[str] = Field(default_factory=list)


class CpuOut(BaseModel):
    model_config = ConfigDict(extra="allow")

    status: str
    name: str | None = None
    architecture: str | None = None
    physical_cores: int | None = None
    logical_cores: int | None = None
    total_memory_bytes: int | None = None
    available_memory_bytes: int | None = None
    supported_precisions: list[str] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)


class SoftwareOut(BaseModel):
    model_config = ConfigDict(extra="allow")

    os: str | None = None
    os_release: str | None = None
    machine: str | None = None
    python_version: str | None = None
    torch_version: str | None = None
    torch_cuda_build: str | None = None
    torch_hip_build: str | None = None
    triton_version: str | None = None
    triton_installed: bool = False
    driver_version: str | None = None
    cuda_available: bool = False
    cuda_device_count: int = 0
    notes: list[str] = Field(default_factory=list)


class DeploymentOut(BaseModel):
    model_config = ConfigDict(extra="allow")

    mode: str
    execution_host: str = "backend"
    notes: list[str] = Field(default_factory=list)


class IssueOut(BaseModel):
    model_config = ConfigDict(extra="allow")

    code: str
    severity: str
    message: str
    details: dict | None = None


class SelectionOut(BaseModel):
    model_config = ConfigDict(extra="allow")

    requested: str
    selected_device: str
    reason: str
    fallback_used: bool = False
    candidates: list[str] = Field(default_factory=list)


class HardwareOut(BaseModel):
    model_config = ConfigDict(extra="allow", populate_by_name=True)

    schema_id: str = Field(alias="schema", default="fable.hardware/1")
    timestamp: str
    selection: SelectionOut
    devices: list[DeviceOut]
    cpu: CpuOut
    software: SoftwareOut
    deployment: DeploymentOut
    capabilities: dict = Field(default_factory=dict)
    issues: list[IssueOut] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)


class DevicesOut(BaseModel):
    model_config = ConfigDict(extra="allow")

    selection: SelectionOut
    devices: list[DeviceOut]
    timestamp: str | None = None


class EnvironmentOut(BaseModel):
    model_config = ConfigDict(extra="allow")

    timestamp: str | None = None
    software: SoftwareOut
    cpu: CpuOut
    deployment: DeploymentOut
    notes: list[str] = Field(default_factory=list)


class CapabilitiesOut(BaseModel):
    model_config = ConfigDict(extra="allow")

    schema_id: str = Field(alias="schema", default="fable.capabilities/1")
    selected_device: str | None = None
    backends: dict
    precisions: dict
    kernels: dict
    device_selection: dict
    integrations: dict


class DeviceSelectRequest(BaseModel):
    device: str = Field(
        default="auto",
        description="One of auto, cpu, cuda, cuda:<index>. Validated against probed devices.",
        pattern=r"^(auto|cpu|cuda|cuda:[0-9]+)$",
    )


class DeviceSelectResponse(BaseModel):
    model_config = ConfigDict(extra="allow")

    selection: SelectionOut
    capabilities: dict


class ExecutionPlanOut(BaseModel):
    model_config = ConfigDict(extra="allow")

    requested_device: str | None = None
    selected_device: str | None = None
    mode: str
    backend: str | None = None
    available_strategies: list[str] = Field(default_factory=list)
    feasible: bool = False
    fallback: str | None = None
    reasons: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    required_bytes: int | None = None
    free_bytes: int | None = None
    error: dict | None = None
    capabilities_used: dict = Field(default_factory=dict)


class AnalysisResponse(BaseModel):
    model_config = ConfigDict(extra="allow")

    summary: dict
    graph: dict
    capture: dict
    patterns: dict
    plan: dict
    execution_plan: ExecutionPlanOut | None = None
    notes: list[str] = Field(default_factory=list)
    environment: dict | None = None


class OptimizeResponse(BaseModel):
    model_config = ConfigDict(extra="allow")

    executed: bool | None = None
    verified: bool | None = None
    execution_strategy: str | None = None
    execution_plan: ExecutionPlanOut | None = None
    speedup: float | None = None
    job_id: str | None = None
    status: str | None = None


class JobResponse(BaseModel):
    model_config = ConfigDict(extra="allow")

    id: str
    status: str
    result: dict | None = None


class BenchmarkOut(BaseModel):
    model_config = ConfigDict(extra="allow")

    benchmark_id: int
    source: str
    kind: str | None = None
    kernel: str | None = None
    workload: dict | None = None
    config: dict | None = None
    result: dict | None = None
    correctness: dict | None = None
    environment: dict | None = None
    created_at: str | None = None
    note: str
