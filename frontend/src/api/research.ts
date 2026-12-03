// Types for the Phase 3-6 read-only research endpoints. The dashboard renders
// what these endpoints return; it does not recompute ratios, causes or impact.

export type EvidenceCategory = "measured" | "calculated" | "estimated" | "hypothetical" | "unavailable";

export interface Dims {
  M?: number | null;
  K?: number | null;
  H?: number | null;
  N?: number | null;
}

export interface AtlasEntry {
  experiment_id: number;
  created_at: string;
  kind: string | null;
  kernel: string | null;
  dims: Dims;
  dtype: string | null;
  strategy?: string | null;
  config?: Record<string, unknown>;
  performance: {
    baseline_median_ms: number | null;
    candidate_median_ms: number | null;
    candidate_strategy: string | null;
    executed_strategy: string | null;
    ratio: number | null;
    samples_n: number | null;
    first_call_ms: number | null;
    block_median_ms?: number | null;
    single_median_ms?: number | null;
  };
  correctness: { status: string; allclose: boolean | null };
  explanation: {
    available: boolean | null;
    verdict?: string | null;
    comparison_class?: string | null;
    ratio?: number | null;
    reason?: string;
  };
  flag_codes: string[];
  labels?: Record<string, string>;
  evidence_rows?: number | null;
  missing_evidence?: string[];
}

export interface AtlasSearch {
  schema: string;
  filters: Record<string, unknown>;
  n: number;
  total: number;
  excluded_by_filter: number;
  entries: AtlasEntry[];
}

export interface ResearchOverview {
  schema: string;
  environment: Record<string, string | number | boolean | null>;
  store: {
    path: string;
    integrity: string;
    experiments: number;
    evidence_rows: number;
    orphan_evidence: number;
    predictions: number;
    prediction_evaluations: number;
    baseline_suspect_records: number;
    schema_versions: number[];
    pending_migrations: number[];
  };
  counts: {
    experiments: number;
    evidence_rows: number;
    explanations_available: number;
    evaluated_predictions: number;
    registered_predictions: number;
  };
  by_kernel: Record<string, number>;
  by_correctness: Record<string, number>;
  exclusions: {
    baseline_suspect: { n: number; experiment_ids: number[] };
    no_baseline: { n: number; experiment_ids: number[] };
  };
  hardware_groups: number;
  recent: Array<{
    experiment_id: number;
    created_at: string;
    kernel: string | null;
    dims: Dims;
    dtype: string | null;
    strategy: string | null;
    baseline_median_ms: number | null;
    candidate_median_ms: number | null;
    ratio: number | null;
    correctness: string;
    flag_codes: string[];
    explanation_available: boolean;
    explanation_verdict: string | null;
  }>;
}

export type CauseStatus = "verified" | "inferred" | "suspected" | "unknown";

export interface WhyCause {
  cause_id: string;
  title: string | null;
  claim: string | null;
  status: CauseStatus;
  subject_path: string | null;
  evidence: unknown[];
  calculation: unknown;
  source: unknown;
  limitations: string[];
  missing_evidence: string[];
  counter_test: {
    kind: string | null;
    description: string | null;
    status: "not_run";
    executed: false;
  } | null;
}

export interface WhyRecord {
  schema: string;
  generated_at: string;
  experiment_id: number;
  kernel: string | null;
  run_started_at: string | null;
  generation_mode: string | null;
  headline: {
    class: string | null;
    label: string;
    text: string | null;
    ratio: number | null;
    candidate_strategy: string | null;
  };
  performance: {
    candidate_strategy: string | null;
    baseline_median_ms: number | null;
    candidate_median_ms: number | null;
    ratio: number | null;
    comparison_class: string | null;
    samples_n: number | null;
    p10_ms: number | null;
    p90_ms: number | null;
    correctness: unknown;
    correctness_status: string;
    first_call_ms: number | null;
    quality_warnings: string[];
  };
  causes: Record<CauseStatus, WhyCause[]>;
  evidence_completeness: Record<string, unknown>;
  counter_tests: Array<{
    cause_id: string;
    subject_path: string | null;
    kind: string | null;
    description: string | null;
    status: "not_run";
    executed: false;
  }>;
  reproducibility: {
    hardware_fingerprint: string | null;
    installation_id: string | null;
    gpu_name: string | null;
    compute_capability: string | null;
    driver_version: string | null;
    torch_version: string | null;
    triton_version: string | null;
    cuda_version: string | null;
    kernel_source_sha256: string[];
    dims: Dims;
    dtype: string | null;
    strategy: string | null;
    config: Record<string, unknown>;
    evidence_schema_versions: string[];
    created_at: string | null;
  };
  data_quality: {
    flags: string[];
    baseline_stability: unknown;
    historical_record: boolean;
    baseline_suspect: boolean;
  };
  prediction_evaluations: Array<{
    prediction_id: string;
    method: string | null;
    predicted_direction: string | null;
    temporal: string | null;
    excluded_reason: string | null;
    agreement: string | null;
    confidence: string | null;
  }>;
}

export interface ExperimentRecordResponse {
  detail: Record<string, any>;
  why: WhyRecord | { available: false; reason: string };
}

export interface FailureRecord {
  schema: string;
  experiment_id: number;
  categories: string[];
  observed: {
    baseline_median_ms: number | null;
    candidate_median_ms: number | null;
    ratio: number | null;
    correctness: string;
    executed: boolean | null;
    quality_flags: string[];
    hardware_fingerprint: string | null;
  };
  supporting_evidence: {
    explanation_available: boolean;
    explanation_verdict: string | null;
    comparison_class: string | null;
    cause_statuses: Record<string, string>;
    evidence_rows: number | null;
  };
  missing_evidence: string[];
  suggested_counter_test: { cause_id: string; counter_test: unknown } | null;
  counter_test_executed: false;
}

export interface FailureCatalogue {
  schema: string;
  n: number;
  records: FailureRecord[];
  by_category: Record<string, number[]>;
}

export interface PredictionMetrics {
  schema: string;
  model_version: string;
  generated_at: string;
  sample: {
    registered: number;
    historical_label: number;
    evaluated: number;
    unevaluated: number;
    pre_run: number;
    post_hoc: number;
    timing_unverified: number;
  };
  direction: {
    scored: number;
    matches: number;
    accuracy: number | null;
    prediction_ids: string[];
    abstentions: string[];
  };
  magnitude: {
    n: number;
    mean_abs_ratio_error: number | null;
    max_abs_ratio_error: number | null;
  };
  mechanisms: { evaluated: number; supported: number; rate: number | null };
  calibration: Record<string, { n: number; matches: number; accuracy: number | null }>;
  exclusions: Record<string, { n: number; prediction_ids: string[] }>;
  reliability: { status: string; note: string };
}

export interface PredictionsResponse {
  registrations: Array<{
    prediction_id: string;
    method: string | null;
    prediction: Record<string, any> | null;
    registered_at: string | null;
  }>;
  evaluations: Array<{
    prediction_id: string;
    experiment_id: number;
    method: string | null;
    predicted_direction: string | null;
    confidence: string | null;
    registered_at: string | null;
    temporal_classification: string | null;
    excluded_reason: string | null;
    direction: Record<string, any> | null;
    magnitude: Record<string, any> | null;
    mechanisms: unknown[] | null;
    evaluated_at: string | null;
  }>;
  metrics: PredictionMetrics;
  note: string | null;
}

export interface ImpactEnvelope {
  schema: string;
  impact_id: string;
  kind: string;
  evidence_category: EvidenceCategory;
  model_version: string;
  source_experiment_ids: number[];
  source_measurements: Record<string, any>;
  assumptions: Record<string, any>;
  result: Record<string, any>;
  unit: string | null;
  limitations: string[];
  generated_at: string;
}

export interface ImpactReport {
  report: Record<string, any> & { schema: string };
  json: string;
  csv: string;
  markdown: string;
}

export interface CandidateList {
  usable: Array<{
    experiment_id: number;
    kernel: string | null;
    strategy: string;
    baseline_median_ms: number;
    candidate_median_ms: number;
    ratio: number;
    hardware_fingerprint: string | null;
  }>;
  refused: Array<{ experiment_id: number; reason: string }>;
}

export function dimsLabel(dims?: Dims | null): string {
  if (!dims) return "—";
  const parts = [dims.M, dims.K, dims.H, dims.N].map((value) =>
    value === undefined || value === null ? "?" : value,
  );
  return parts.every((part) => part === "?") ? "—" : parts.join("×");
}
