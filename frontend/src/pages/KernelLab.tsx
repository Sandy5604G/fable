import { useState } from "react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { Beaker, Binary, Code2, Cpu, Play, ShieldCheck, Timer } from "lucide-react";
import { api, fmtMs, fmtX } from "../api/client";
import type { BenchmarkResponse, DType, ExecuteResponse, LabKernel, LabWorkload, VerifyResponse } from "../api/types";
import { useAction, useApi } from "../hooks/useApi";
import { chart } from "../chartTheme";
import {
  Badge,
  CodeBlock,
  EmptyState,
  KeyValue,
  LoadingError,
  Notice,
  NumberField,
  Panel,
  PanelTitle,
  SelectField,
  Spinner,
  Stat,
  Toggle,
} from "../components/ui";

const KERNELS: Array<{ value: LabKernel; label: string }> = [
  { value: "fused_mlp", label: "fused_mlp — fused MLP" },
  { value: "matmul", label: "matmul — tiled GEMM" },
  { value: "matmul_gelu", label: "matmul_gelu — GEMM + epilogue" },
  { value: "activation", label: "activation — GELU/ReLU/SiLU" },
  { value: "gated_elementwise", label: "gated_elementwise — SwiGLU" },
  { value: "softmax", label: "softmax" },
  { value: "layernorm", label: "layernorm" },
];

export default function KernelLab() {
  const [workload, setWorkload] = useState<LabWorkload>({
    kernel: "fused_mlp",
    M: 512,
    K: 1024,
    H: 2048,
    N: 1024,
    dtype: "float32",
    activation: "gelu",
    gated: false,
    warmup: 10,
    reps: 30,
  });
  const [executed, setExecuted] = useState<ExecuteResponse | null>(null);
  const [verified, setVerified] = useState<VerifyResponse | null>(null);
  const [benchmark, setBenchmark] = useState<BenchmarkResponse | null>(null);

  const kernels = useApi<{ kernels: any[] }>(() => api.get("/kernels"), []);
  const source = useApi<{ name: string; source: string; helpers?: Record<string, string> }>(
    () => api.get(`/kernels/${workload.kernel}/source`),
    [workload.kernel],
  );

  const execute = useAction(async () => {
    const result = await api.post<ExecuteResponse>("/execute", { workload });
    setExecuted(result);
    return result;
  });
  const verify = useAction(async () => {
    const result = await api.post<VerifyResponse>("/verify", { workload });
    setVerified(result);
    return result;
  });
  const runBenchmark = useAction(async () => {
    const result = await api.post<BenchmarkResponse>("/benchmark", { workload, include_baseline: true });
    setBenchmark(result);
    return result;
  });

  const update = <K extends keyof LabWorkload>(key: K, value: LabWorkload[K]) =>
    setWorkload((prev) => ({ ...prev, [key]: value }));

  const anyLoading = execute.loading || verify.loading || runBenchmark.loading;
  const samples = (benchmark?.optimized?.stats?.samples_ms ?? []).map((value, index) => ({ idx: index + 1, ms: value }));
  const baselineSamples = (benchmark?.baseline?.stats?.samples_ms ?? []).map((value, index) => ({ idx: index + 1, ms: value }));

  return (
    <div className="space-y-6">
      <div className="flex flex-col gap-3 lg:flex-row lg:items-end lg:justify-between">
        <div>
          <h1 className="text-2xl font-semibold tracking-tight text-slate-100">Kernel Lab</h1>
          <p className="mt-1 max-w-3xl text-sm leading-relaxed text-slate-500">
            Run a single Triton kernel directly on the selected device with synthetic but real tensors. Execution,
            verification and timing are separate actions, and verification always compares against the
            PyTorch reference.
          </p>
        </div>
        <div className="flex flex-wrap gap-2">
          <button className="btn-ghost" disabled={anyLoading} onClick={() => execute.run().catch(() => undefined)}>
            <Play className="h-4 w-4" /> Execute
          </button>
          <button className="btn-ghost" disabled={anyLoading} onClick={() => verify.run().catch(() => undefined)}>
            <ShieldCheck className="h-4 w-4" /> Verify
          </button>
          <button className="btn-primary" disabled={anyLoading} onClick={() => runBenchmark.run().catch(() => undefined)}>
            <Timer className="h-4 w-4" /> Benchmark
          </button>
        </div>
      </div>

      {anyLoading ? <Spinner label="Running on the selected device (first call also compiles the Triton kernel)" /> : null}
      <div className="space-y-2">
        <LoadingError error={execute.error} />
        <LoadingError error={verify.error} />
        <LoadingError error={runBenchmark.error} />
      </div>

      <div className="grid gap-5 xl:grid-cols-[360px_minmax(0,1fr)]">
        <Panel className="h-fit">
          <PanelTitle title="Workload" icon={<Beaker className="h-4 w-4" />} subtitle="Bounds are validated before allocation; unsafe shapes are rejected." />
          <div className="space-y-3">
            <SelectField label="Kernel" value={workload.kernel} onChange={(value) => update("kernel", value)} options={KERNELS} />
            <div className="grid grid-cols-2 gap-3">
              <NumberField label="M" value={workload.M} onChange={(v) => update("M", v)} min={1} max={16384} />
              <NumberField label="K" value={workload.K} onChange={(v) => update("K", v)} min={1} max={16384} />
              <NumberField label="H" value={workload.H} onChange={(v) => update("H", v)} min={1} max={16384} hint="hidden dim (fused MLP)" />
              <NumberField label="N" value={workload.N} onChange={(v) => update("N", v)} min={1} max={16384} />
            </div>
            <div className="grid grid-cols-2 gap-3">
              <SelectField
                label="Dtype"
                value={workload.dtype}
                onChange={(value) => update("dtype", value as DType)}
                options={[
                  { value: "float32", label: "float32" },
                  { value: "float16", label: "float16" },
                  { value: "bfloat16", label: "bfloat16" },
                ]}
              />
              <SelectField
                label="Activation"
                value={workload.activation}
                onChange={(value) => update("activation", value)}
                options={[
                  { value: "gelu", label: "GELU" },
                  { value: "relu", label: "ReLU" },
                  { value: "silu", label: "SiLU" },
                  { value: "tanh_gelu", label: "tanh-GELU" },
                  { value: "sigmoid", label: "sigmoid" },
                ]}
              />
            </div>
            <Toggle label="Gated (SwiGLU/GEGLU)" checked={workload.gated} onChange={(value) => update("gated", value)} />
            <div className="grid grid-cols-2 gap-3">
              <NumberField label="Warm-up" value={workload.warmup ?? 10} onChange={(v) => update("warmup", v)} min={0} max={100} />
              <NumberField label="Reps" value={workload.reps ?? 30} onChange={(v) => update("reps", v)} min={1} max={500} />
            </div>
          </div>
          <div className="mt-4">
            <Notice tone="info">
              {workload.kernel === "fused_mlp"
                ? "The fused kernel keeps the hidden activation in registers. If BLOCK_N < N the gate projection is recomputed per N-tile; measure it instead of assuming a speedup."
                : workload.kernel === "matmul"
                  ? "Tiled GEMM with fp32 accumulation and IEEE input precision for float32 operands."
                  : "Outputs are compared against the PyTorch reference before any timing is trusted."}
            </Notice>
          </div>
        </Panel>

        <div className="space-y-5">
          <Panel delay={0.03}>
            <PanelTitle title="Execution" icon={<Cpu className="h-4 w-4" />} subtitle="Output statistics prove the kernel produced finite values." />
            {executed ? (
              <div className="space-y-3">
                <div className="flex flex-wrap items-center gap-2">
                  <Badge tone="good">{executed.device}</Badge>
                  <Badge tone="info">{executed.kernel}</Badge>
                  <Badge tone={executed.output.finite ? "good" : "bad"}>
                    {executed.output.finite ? "all finite" : "NaN/Inf present"}
                  </Badge>
                  {executed.config ? <Badge>{Object.entries(executed.config).map(([k, v]) => `${k}=${v}`).join(" ")}</Badge> : null}
                </div>
                <KeyValue
                  items={[
                    ["Shape", executed.output.shape.join(" × ")],
                    ["Dtype", executed.output.dtype],
                    ["Min", executed.output.min],
                    ["Max", executed.output.max],
                    ["Mean", executed.output.mean],
                    ["Median latency", fmtMs(executed.timing.stats.median_ms)],
                    ["P95 latency", fmtMs(executed.timing.stats.p95_ms)],
                    ["Mode", executed.timing.execution_mode],
                  ]}
                />
              </div>
            ) : (
              <EmptyState title="No execution yet" hint="Press Execute to run the selected kernel on the selected device." icon={<Binary className="h-6 w-6" />} />
            )}
          </Panel>

          <Panel delay={0.06}>
            <PanelTitle
              title="Verification"
              icon={<ShieldCheck className="h-4 w-4" />}
              subtitle="Exact equality is reported separately from tolerance-based equivalence."
              right={verified ? <Badge tone={verified.verified ? "good" : "bad"}>{verified.verified ? "verified" : "failed"}</Badge> : undefined}
            />
            {verified ? (
              <div className="space-y-3">
                <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-4">
                  <Stat label="Max abs error" value={verified.metrics.max_abs_error} tone={verified.verified ? "good" : "bad"} />
                  <Stat label="Mean abs error" value={verified.metrics.mean_abs_error} />
                  <Stat label="RMSE" value={verified.metrics.rmse} />
                  <Stat label="Cosine similarity" value={verified.metrics.cosine_similarity} tone="accent" />
                </div>
                <KeyValue
                  items={[
                    ["Allclose", verified.verified ? "yes" : "no"],
                    ["Exact equality", verified.exact ? "yes" : "no"],
                    ["Tolerance", `rtol=${verified.metrics.rtol} atol=${verified.metrics.atol}`],
                    ["NaN / Inf", `${verified.metrics.nan_count ?? 0} / ${verified.metrics.inf_count ?? 0}`],
                    ["Numel", verified.metrics.numel],
                    ["Dtype", verified.metrics.dtype],
                  ]}
                />
                <Notice tone="info">{verified.note}</Notice>
              </div>
            ) : (
              <EmptyState title="Not verified yet" hint="Press Verify to compare against the PyTorch reference." />
            )}
          </Panel>

          <Panel delay={0.09}>
            <PanelTitle
              title="Benchmark"
              icon={<Timer className="h-4 w-4" />}
              subtitle="CUDA events per repetition, warm-up discarded, median and P95 reported."
              right={benchmark?.speedup ? <Badge tone={benchmark.speedup >= 1 ? "good" : "warn"}>{fmtX(benchmark.speedup)}</Badge> : undefined}
            />
            {benchmark ? (
              <div className="space-y-4">
                <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-4">
                  <Stat label="FABLE median" value={fmtMs(benchmark.optimized.stats.median_ms)} tone="accent" />
                  <Stat label="FABLE P95" value={fmtMs(benchmark.optimized.stats.p95_ms)} />
                  <Stat label="PyTorch median" value={fmtMs(benchmark.baseline?.stats.median_ms)} />
                  <Stat
                    label="Speedup"
                    value={fmtX(benchmark.speedup)}
                    tone={benchmark.speedup && benchmark.speedup >= 1 ? "good" : "warn"}
                    hint="measured, not assumed"
                  />
                </div>
                {samples.length ? (
                  <div className="h-56 w-full">
                    <ResponsiveContainer width="100%" height="100%">
                      <BarChart data={samples.map((point, index) => ({ ...point, baseline: baselineSamples[index]?.ms }))}>
                        <CartesianGrid stroke={chart.grid} vertical={false} />
                        <XAxis dataKey="idx" stroke={chart.axis} fontSize={11} tickLine={false} axisLine={false} />
                        <YAxis stroke={chart.axis} fontSize={11} tickLine={false} axisLine={false} unit="ms" width={52} />
                        <Tooltip contentStyle={chart.tooltip} />
                        <Bar dataKey="baseline" name="PyTorch" fill={chart.reference} fillOpacity={0.45} radius={[2, 2, 0, 0]} />
                        <Bar dataKey="ms" name="FABLE" fill={chart.candidate} radius={[2, 2, 0, 0]} />
                      </BarChart>
                    </ResponsiveContainer>
                  </div>
                ) : null}
                {benchmark.kernel_metadata ? (
                  <KeyValue
                    items={[
                      ["Registers/thread", benchmark.kernel_metadata.n_regs ?? "—"],
                      ["Spills", benchmark.kernel_metadata.n_spills ?? "—"],
                      ["Shared memory", benchmark.kernel_metadata.shared_memory_bytes ?? "—"],
                      ["Compiled kernel", benchmark.kernel_metadata.name ?? "—"],
                      ["Correction", benchmark.correctness?.allclose ? "verified before timing" : "not verified"],
                      ["Experiment", benchmark.experiment_id ?? "—"],
                    ]}
                  />
                ) : null}
              </div>
            ) : (
              <EmptyState title="No benchmark yet" hint="Press Benchmark to time both paths with the same harness." />
            )}
          </Panel>

          <Panel delay={0.12}>
            <PanelTitle
              title="Kernel source"
              icon={<Code2 className="h-4 w-4" />}
              subtitle="The exact Triton source loaded from the package, including helpers."
              right={<Badge tone={source.data ? "good" : "warn"}>{workload.kernel}</Badge>}
            />
            {source.loading ? (
              <Spinner label="Loading source" />
            ) : source.data ? (
              <CodeBlock code={source.data.source} maxHeight={340} />
            ) : (
              <EmptyState title="Source unavailable" hint="This kernel may not expose a source view." />
            )}
            <div className="mt-3"><LoadingError error={source.error} /></div>
            {kernels.data ? (
              <p className="mt-3 text-[11px] leading-relaxed text-slate-600">
                {kernels.data.kernels.find((k) => k.name === workload.kernel)?.description ?? ""}
              </p>
            ) : null}
          </Panel>
        </div>
      </div>
    </div>
  );
}
