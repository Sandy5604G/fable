export type DType = "float32" | "float16" | "bfloat16";
export type Strategy = "grid" | "random" | "bayes" | "evolutionary" | "grpo";
export type LabKernel =
  | "fused_mlp"
  | "matmul"
  | "matmul_gelu"
  | "activation"
  | "gated_elementwise"
  | "softmax"
  | "layernorm";

export interface GpuInfo {
  available: boolean;
  name: string | null;
  device_index: number;
  total_memory_bytes: number | null;
  total_memory_gib: number | null;
  compute_capability: string | null;
  multiprocessor_count: number | null;
  clock_rate_khz: number | null;
  memory_clock_rate_khz: number | null;
  memory_bus_width_bits: number | null;
  shared_memory_per_block: number | null;
  shared_memory_per_block_optin: number | null;
  registers_per_multiprocessor: number | null;
  architecture: string | null;
  notes?: string[];
  compatibility?: { level: string; messages?: string[] };
}

export interface Health {
  status: string;
  fable_version: string;
  uptime_s: number;
  cuda_available: boolean;
  triton_available: boolean;
  gpu_name: string | null;
  device: string;
  timestamp: string;
}

export interface Hardware {
  platform: Record<string, string>;
  python_executable: string;
  torch_version?: string;
  cuda_build?: string | null;
  triton_version?: string | null;
  cuda?: Record<string, unknown>;
  gpu?: GpuInfo;
}

export interface TemplateWorkload {
  template: string;
  dims?: Record<string, number>;
  batch?: number;
  seq?: number | null;
  dtype?: DType;
  device?: string;
}

export interface Dims {
  M?: number | null;
  K?: number | null;
  H?: number | null;
  N?: number | null;
}

export interface PlanReasonSet {
  reasons: string[];
  warnings: string[];
}

export interface Candidate {
  pattern: string;
  label: string;
  kernel: string | null;
  op_ids: string[];
  eligible: boolean;
  reasons: string[];
  warnings?: string[];
  activation: string | null;
  gated: boolean;
  dims: Dims;
  dtype: string;
  coverage_pct?: number;
  provenance?: string[];
}

export interface AnalysisPlan {
  candidate: Candidate | null;
  decision: string;
  config: Record<string, number> | null;
  reasons: string[];
  warnings: string[];
  traffic?: Record<string, any> | null;
  occupancy?: Record<string, any> | null;
  execution: Record<string, any>;
  graphs?: { original: any[]; optimized: any[] };
}

export interface AnalyzeResponse {
  summary: {
    model_class: string;
    source_kind: string;
    op_count: number;
    unsupported_ops: number;
    sequence: string[];
    best_pattern: string | null;
    decision: string;
    executable: boolean;
    dims: Dims | null;
    dtype: string | null;
    candidate_count: number;
    gpu: GpuInfo;
  };
  graph: {
    ops: Array<{
      id: string;
      kind: string;
      supported: boolean;      tensor?: { shape?: number[] | null; dtype?: string | null } | null;
      inputs?: string[];
      outputs?: string[];
      attrs?: Record<string, any>;
      source?: string | null;
    }>;
    inputs?: string[];
    outputs?: string[];
    unsupported_ops?: string[];
  };
  capture: {
    model_class: string;
    notes: string[];
    example_shapes: number[][];
    param_shapes: Record<string, number[]>;
    fx_code: string | null;
  };
  patterns: { candidates: Candidate[]; notes?: string[] };
  plan: AnalysisPlan;
  notes: string[];
  environment: Record<string, any>;
  execution_plan?: ExecutionPlan | null;
}

export interface ExecutionPlanError {
  code: string;
  message: string;
  details?: Record<string, any>;
  fallback_available?: boolean;
  fallback?: string | null;
  suggested_action?: string | null;
}

export interface ExecutionPlan {
  requested_device: string | null;
  selected_device: string | null;
  mode: "triton_cuda" | "pytorch_cuda" | "cpu_reference" | "analysis_only" | "unsupported";
  backend: string | null;
  available_strategies: string[];
  feasible: boolean;
  fallback: string | null;
  reasons: string[];
  warnings: string[];
  required_bytes: number | null;
  free_bytes: number | null;
  error: ExecutionPlanError | null;
  capabilities_used: Record<string, any>;
}

export interface HardwareDevice {
  device_id: string;
  device_type: string;
  status: string;
  name: string | null;
  vendor: string | null;
  architecture: string | null;
  compute_capability: string | null;
  total_memory_bytes: number | null;
  total_memory_gib: number | null;
  free_memory_bytes: number | null;
  free_memory_gib: number | null;
  multiprocessor_count: number | null;
  supported_precisions: string[];
  triton_status: string;
  notes: string[];
}

export interface HardwareCpu {
  status: string;
  name: string | null;
  architecture: string | null;
  physical_cores: number | null;
  logical_cores: number | null;
  total_memory_bytes: number | null;
  available_memory_bytes: number | null;
  supported_precisions: string[];
  notes: string[];
}

export interface HardwareSoftware {
  os: string | null;
  os_release: string | null;
  machine: string | null;
  python_version: string | null;
  torch_version: string | null;
  torch_cuda_build: string | null;
  torch_hip_build: string | null;
  triton_version: string | null;
  triton_installed: boolean;
  driver_version: string | null;
  cuda_available: boolean;
  cuda_device_count: number;
  notes: string[];
}

export interface HardwareIssue {
  code: string;
  severity: "error" | "warning" | "info";
  message: string;
  details?: Record<string, any> | null;
}

export interface HardwareSnapshot {
  schema: string;
  timestamp: string;
  selection: {
    requested: string;
    selected_device: string;
    reason: string;
    fallback_used: boolean;
    candidates: string[];
  };
  devices: HardwareDevice[];
  cpu: HardwareCpu;
  software: HardwareSoftware;
  deployment: { mode: string; execution_host: string; notes: string[] };
  capabilities: {
    schema: string;
    selected_device: string | null;
    backends: Record<string, { status: string; device?: string | null; reason?: string; compilation?: string }>;
    precisions: Record<string, { cuda: boolean; cpu: boolean }>;
    kernels: Record<string, { implemented: boolean; requires: string; status: string }>;
    device_selection: Record<string, any>;
    integrations: Record<string, string>;
  };
  issues: HardwareIssue[];
  notes: string[];
}

export interface Stats {
  median_ms: number;
  mean_ms: number;
  p95_ms?: number;
  min_ms?: number;
  max_ms?: number;
  samples_ms?: number[];
  [key: string]: any;
}

export interface BenchmarkValue {
  label: string;
  device: string;
  execution_mode: string;
  backend?: string | null;
  dims?: Record<string, number | null> | null;
  dtype?: string | null;
  config?: Record<string, unknown> | null;
  stats: Stats;
  tokens?: number | null;
  tokens_per_second?: number | null;
  peak_memory_bytes?: number | null;
  memory_delta_bytes?: number | null;
  compile_time_ms?: number | null;
  first_call_ms?: number | null;
  notes?: string[];
  environment?: Record<string, any>;
}

export interface CorrectnessMetrics {
  shape: number[];
  dtype: string;
  numel: number;
  exact_equal: boolean;
  allclose: boolean;
  rtol: number;
  atol: number;
  max_abs_error: number;
  mean_abs_error: number;
  rmse: number;
  max_rel_error: number;
  mean_rel_error: number;
  cosine_similarity: number;
  nan_count?: number;
  inf_count?: number;
}

export interface Comparison {
  baseline_label: string;
  optimized_label: string;
  baseline_median_ms: number;
  optimized_median_ms: number;
  speedup: number;
  latency_reduction_pct: number;
}

export interface LabWorkload {
  kernel: LabKernel;
  M: number;
  K: number;
  H: number;
  N: number;
  dtype: DType;
  activation: string;
  gated: boolean;
  config?: Record<string, number> | null;
  device?: string;
  warmup?: number;
  reps?: number;
  seed?: number;
}

export interface ExecuteResponse {
  kernel: string;
  device: string;
  dims: Dims;
  config: Record<string, number> | null;
  output: { shape: number[]; dtype: string; finite: boolean; min: number; max: number; mean: number };
  timing: BenchmarkValue;
  environment: Record<string, any>;
}

export interface VerifyResponse {
  kernel: string;
  dims: Dims;
  dtype: string;
  metrics: CorrectnessMetrics;
  verified: boolean;
  exact: boolean;
  note: string;
}

export interface BenchmarkResponse {
  kernel: string;
  device: string;
  execution_mode: string;
  dtype: string;
  dims: Dims;
  config: Record<string, number> | null;
  allocated_bytes?: number | null;
  correctness: CorrectnessMetrics;
  optimized: BenchmarkValue;
  baseline?: BenchmarkValue | null;
  comparison?: Comparison | null;
  speedup?: number | null;
  kernel_metadata?: Record<string, any> | null;
  environment: Record<string, any>;
  experiment_id?: number | null;
}

export interface Trial {
  config: Record<string, number>;
  latency_ms: number | null;
  ok: boolean;
  error?: string | null;
  correctness?: CorrectnessMetrics | null;
  source?: string;
}

export interface AutotuneResponse {
  kernel: string;
  strategy: Strategy;
  best_config: Record<string, number> | null;
  best_latency_ms: number | null;
  baseline_latency_ms: number | null;
  speedup: number | null;
  space: Record<string, any>;
  cached: boolean;
  notes: string[];
  training?: Record<string, any> | null;
  elapsed_s: number;
  trials: Trial[];
  summary: { trials: number; valid: number; invalid: number; best_latency_ms: number | null };
  baseline?: BenchmarkValue;
  strategy_note?: string;
  experiment_id?: number | null;
}

export interface ProfilePoint {
  sweep: string;
  M: number;
  K: number;
  N: number;
  fused_ms?: number;
  baseline_ms?: number;
  speedup?: number | null;
  max_abs_error?: number;
  verified?: boolean;
  error?: string;
}

export interface ProfileResponse {
  kernel: string;
  dtype: string;
  device: string;
  points: ProfilePoint[];
  note: string;
}

export interface OptimizeResponse {
  analysis: AnalyzeResponse;
  executed: boolean;
  correctness: CorrectnessMetrics | null;
  verified: boolean;
  baseline: BenchmarkValue | null;
  optimized: BenchmarkValue | null;
  comparison: Comparison | null;
  speedup: number | null;
  autotune: AutotuneResponse | null;
  best_config: Record<string, number> | null;
  strategies: Record<string, { median_ms: number; correctness: CorrectnessMetrics }> | null;
  execution_strategy: string | null;
  compile_time_ms: number | null;
  kernel_metadata: Record<string, any> | null;
  notes: string[];
  experiment_id: number | null;
  environment: Record<string, any>;
  execution_plan?: ExecutionPlan | null;
}

export interface Experiment {
  id: number;
  created_at: string;
  kind: string;
  kernel: string | null;
  strategy: string | null;
  workload?: Record<string, any> | null;
  config?: Record<string, any> | null;
  result?: Record<string, any> | null;
  correctness?: Record<string, any> | null;
  notes?: string | null;
}

export interface KernelInfo {
  name: string;
  label: string;
  description: string;
  status: string;
  [key: string]: any;
}

export interface TemplateInfo {
  key: string;
  label: string;
  description: string;
  dims: Record<string, number>;
  source: string;
}

export interface ChatResultTable {
  columns: string[];
  rows: string[][];
  note?: string;
  updated?: string;
}

export interface ChatResponse {
  reply: string;
  intent: string;
  engine: string;
  grounded_data?: Record<string, any>;
  suggestions?: string[];
  results?: ChatResultTable;
}

export interface InferenceStatus {
  state: string;
  model_id?: string | null;
  dtype?: string | null;
  device?: string | null;
  last_error?: string | null;
  load_time_s?: number | null;
  dependencies?: Record<string, any>;
  note?: string;
}

export interface MonitorResponse {
  available: boolean;
  gpu: GpuInfo;
  live: Record<string, any> | null;
  memory: {
    free_bytes: number;
    total_bytes: number;
    used_bytes: number;
    torch_reserved_bytes: number;
    torch_allocated_bytes: number;
  } | null;
  triton_compiled_kernels: Record<string, any> | null;
  timestamp: string;
}
