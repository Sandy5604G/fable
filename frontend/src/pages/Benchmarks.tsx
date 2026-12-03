import { chart } from "../chartTheme";
import { useState } from "react";
import { Bar, BarChart, CartesianGrid, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { BarChart3, RefreshCw, Scale } from "lucide-react";
import { api, fmtBytes, fmtMs, fmtX } from "../api/client";
import type { BenchmarkResponse, DType, Experiment, LabKernel } from "../api/types";
import { useAction, useApi } from "../hooks/useApi";
import {
  Badge,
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
} from "../components/ui";

export default function Benchmarks() {
  const [kernel, setKernel] = useState<LabKernel>("fused_mlp");
  const [M, setM] = useState(512);
  const [K, setK] = useState(1024);
  const [H, setH] = useState(2048);
  const [N, setN] = useState(1024);
  const [dtype, setDtype] = useState<DType>("float32");
  const [gated, setGated] = useState(false);
  const [result, setResult] = useState<BenchmarkResponse | null>(null);
  const history = useApi<{ results: Experiment[] }>(() => api.get("/benchmark/results?limit=25"), []);

  const bench = useAction(async () => {
    const response = await api.post<BenchmarkResponse>("/benchmark", {
      workload: { kernel, M, K, H, N, dtype, activation: "gelu", gated, warmup: 10, reps: 30 },
      include_baseline: true,
    });
    setResult(response);
    history.reload();
    return response;
  });

  const bars =
    result && result.baseline
      ? [
          { name: "PyTorch", ms: result.baseline.stats.median_ms },
          { name: "FABLE", ms: result.optimized.stats.median_ms },
        ]
      : [];

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-2xl font-semibold tracking-tight text-slate-100">Benchmark Center</h1>
        <p className="mt-1 max-w-3xl text-sm leading-relaxed text-slate-500">
          Both paths run through the same harness: warm-up, per-repetition CUDA events, median with P95.
          A result is persisted with its environment snapshot so it can be reproduced or audited.
        </p>
      </div>

      <Panel>
        <PanelTitle title="New benchmark" icon={<BarChart3 className="h-4 w-4" />} subtitle="Kernel-lab workloads use synthetic tensors of the requested shape." />
        <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-7">
          <SelectField
            label="Kernel"
            value={kernel}
            onChange={setKernel}
            options={[
              { value: "fused_mlp", label: "fused_mlp" },
              { value: "matmul", label: "matmul" },
              { value: "matmul_gelu", label: "matmul_gelu" },
              { value: "softmax", label: "softmax" },
              { value: "layernorm", label: "layernorm" },
            ]}
          />
          <NumberField label="M" value={M} onChange={setM} min={1} max={16384} />
          <NumberField label="K" value={K} onChange={setK} min={1} max={16384} />
          <NumberField label="H" value={H} onChange={setH} min={1} max={16384} />
          <NumberField label="N" value={N} onChange={setN} min={1} max={16384} />
          <SelectField
            label="Dtype"
            value={dtype}
            onChange={(value) => setDtype(value as DType)}
            options={[
              { value: "float32", label: "float32" },
              { value: "float16", label: "float16" },
              { value: "bfloat16", label: "bfloat16" },
            ]}
          />
          <div className="flex items-end">
            <button className="btn-primary w-full" disabled={bench.loading} onClick={() => bench.run().catch(() => undefined)}>
              {bench.loading ? "Benchmarking…" : "Run benchmark"}
            </button>
          </div>
        </div>
        <div className="mt-3 flex items-center gap-3">
          <label className="flex items-center gap-2 text-xs text-slate-500">
            <input type="checkbox" checked={gated} onChange={(e) => setGated(e.target.checked)} className="accent-fable-500" />
            Gated (SwiGLU/GEGLU)
          </label>
          {bench.loading ? <Spinner label="Verifying, then timing both paths" /> : null}
        </div>
        <div className="mt-3"><LoadingError error={bench.error} /></div>
      </Panel>

      {result ? (
        <Panel delay={0.05}>
          <PanelTitle
            title="Result"
            icon={<Scale className="h-4 w-4" />}
            right={
              <div className="flex gap-2">
                <Badge tone={result.correctness?.allclose ? "good" : "bad"}>
                  {result.correctness?.allclose ? "verified" : "mismatch"}
                </Badge>
                <Badge tone={result.speedup && result.speedup >= 1 ? "good" : "warn"}>{fmtX(result.speedup)}</Badge>
              </div>
            }
          />
          <div className="grid gap-5 lg:grid-cols-[minmax(0,1fr)_minmax(0,1.1fr)]">
            <div className="space-y-3">
              <div className="grid gap-3 sm:grid-cols-2">
                <Stat label="FABLE median" value={fmtMs(result.optimized.stats.median_ms)} tone="accent" />
                <Stat label="FABLE P95" value={fmtMs(result.optimized.stats.p95_ms)} />
                <Stat label="PyTorch median" value={fmtMs(result.baseline?.stats.median_ms)} />
                <Stat label="Speedup" value={fmtX(result.speedup)} tone={result.speedup && result.speedup >= 1 ? "good" : "warn"} />
              </div>
              <KeyValue
                items={[
                  ["Device", result.device],
                  ["Execution mode", result.execution_mode],
                  ["Dims", JSON.stringify(result.dims)],
                  ["Dtype", result.dtype],
                  ["Allocated", fmtBytes(result.allocated_bytes)],
                  ["Correctness", result.correctness?.allclose ? "within tolerance" : "failed"],
                  ["Max abs error", result.correctness?.max_abs_error ?? "—"],
                  ["Cosine", result.correctness?.cosine_similarity ?? "—"],
                  ["Experiment", result.experiment_id ?? "—"],
                ]}
              />
              {result.speedup && result.speedup < 1 ? (
                <Notice tone="warn" title="Slower than the baseline">
                  This is the measured result at this shape on this device. A tiled fused MLP can lose to
                  cuBLAS at small M, and FABLE does not present it as a speedup.
                </Notice>
              ) : null}
            </div>
            <div className="h-64 w-full">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={bars} layout="vertical" margin={{ left: 16, right: 24 }}>
                  <CartesianGrid stroke={chart.grid} horizontal={false} />
                  <XAxis type="number" stroke={chart.axis} fontSize={11} unit="ms" tickLine={false} axisLine={false} />
                  <YAxis dataKey="name" type="category" stroke={chart.axis} fontSize={11} tickLine={false} axisLine={false} width={70} />
                  <Tooltip
                    contentStyle={chart.tooltip}
                  />
                  <Bar dataKey="ms" fill={chart.candidate} radius={[0, 4, 4, 0]} barSize={26} />
                </BarChart>
              </ResponsiveContainer>
            </div>
          </div>
        </Panel>
      ) : null}

      <Panel delay={0.1}>
        <PanelTitle
          title="Stored benchmark runs"
          icon={<BarChart3 className="h-4 w-4" />}
          right={
            <button className="btn-ghost px-2 py-1 text-xs" onClick={() => history.reload()}>
              <RefreshCw className="h-3.5 w-3.5" /> Refresh
            </button>
          }
        />
        {history.loading ? (
          <Spinner label="Loading results" />
        ) : history.data?.results?.length ? (
          <div className="overflow-x-auto">
            <table className="w-full min-w-[680px]">
              <thead>
                <tr>
                  <th className="table-head whitespace-nowrap pb-2">ID</th>
                  <th className="table-head whitespace-nowrap pb-2">Kernel</th>
                  <th className="table-head whitespace-nowrap pb-2 text-right">Speedup</th>
                  <th className="table-head whitespace-nowrap pb-2 text-right">FABLE</th>
                  <th className="table-head whitespace-nowrap pb-2 text-right">PyTorch</th>
                  <th className="table-head whitespace-nowrap pb-2">Verified</th>
                  <th className="table-head whitespace-nowrap pb-2 text-right">When</th>
                </tr>
              </thead>
              <tbody>
                {history.data.results.map((entry) => (
                  <tr key={entry.id}>
                    <td className="table-cell text-xs text-slate-600">#{entry.id}</td>
                    <td className="table-cell font-mono text-xs">{entry.kernel ?? "—"}</td>
                    <td className="table-cell text-right font-mono">
                      <span className={entry.result?.speedup >= 1 ? "text-emerald-300" : "text-amber-300"}>
                        {fmtX(entry.result?.speedup)}
                      </span>
                    </td>
                    <td className="table-cell text-right font-mono text-xs">{fmtMs(entry.result?.optimized_median_ms)}</td>
                    <td className="table-cell text-right font-mono text-xs">{fmtMs(entry.result?.baseline_median_ms)}</td>
                    <td className="table-cell">
                      <Badge tone={entry.correctness?.allclose ? "good" : "bad"}>
                        {entry.correctness?.allclose ? "yes" : "no"}
                      </Badge>
                    </td>
                    <td className="table-cell whitespace-nowrap text-right text-xs text-slate-600">{new Date(entry.created_at).toLocaleString()}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        ) : (
          <EmptyState title="No stored runs" hint="Benchmarks are persisted automatically after a successful run." />
        )}
        <div className="mt-3"><LoadingError error={history.error} /></div>
      </Panel>
    </div>
  );
}
