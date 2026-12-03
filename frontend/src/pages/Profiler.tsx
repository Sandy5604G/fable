import { chart } from "../chartTheme";
import { useState } from "react";
import { CartesianGrid, Line, LineChart, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { Gauge } from "lucide-react";
import { api, fmtMs, fmtX } from "../api/client";
import type { DType, LabKernel, ProfileResponse } from "../api/types";
import { useAction } from "../hooks/useApi";
import {
  Badge,
  EmptyState,
  LoadingError,
  Notice,
  NumberField,
  Panel,
  PanelTitle,
  SelectField,
  Spinner,
  Toggle,
} from "../components/ui";

const M_CHOICES = [1, 8, 32, 128, 512, 1024];

export default function Profiler() {
  const [kernel, setKernel] = useState<LabKernel>("matmul_gelu");
  const [dtype, setDtype] = useState<DType>("float32");
  const [mValues, setMValues] = useState<number[]>([1, 8, 32, 128, 512]);
  const [maxK, setMaxK] = useState(4096);
  const [maxN, setMaxN] = useState(4096);
  const [kSteps, setKSteps] = useState(4);
  const [nSteps, setNSteps] = useState(4);
  const [reps, setReps] = useState(15);
  const [gated, setGated] = useState(false);
  const [result, setResult] = useState<ProfileResponse | null>(null);

  const run = useAction(async () => {
    const response = await api.post<ProfileResponse>("/profiler", {
      kernel,
      dtype,
      activation: "gelu",
      gated,
      m_values: mValues,
      max_k: maxK,
      max_n: maxN,
      k_steps: kSteps,
      n_steps: nSteps,
      reps,
    });
    setResult(response);
    return response;
  });

  const toggleM = (value: number) =>
    setMValues((prev) => (prev.includes(value) ? prev.filter((item) => item !== value) : [...prev, value].sort((a, b) => a - b)));

  const points = result?.points ?? [];
  const mSweep = points.filter((point) => point.sweep === "M sweep" && point.fused_ms);
  const grouped = ["M sweep", "K sweep", "N sweep"].map((sweep) => ({
    sweep,
    rows: points.filter((point) => point.sweep === sweep),
  }));

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-2xl font-semibold tracking-tight text-slate-100">M/K/N Profiler</h1>
        <p className="mt-1 max-w-3xl text-sm leading-relaxed text-slate-500">
          Sweeps shapes across M, K and N. Every point is verified against PyTorch before its timing is
          included; failed points keep their error message instead of disappearing.
        </p>
      </div>

      <Panel>
        <PanelTitle title="Sweep configuration" icon={<Gauge className="h-4 w-4" />} />
        <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-4">
          <SelectField
            label="Kernel"
            value={kernel}
            onChange={setKernel}
            options={[
              { value: "matmul_gelu", label: "matmul_gelu" },
              { value: "matmul", label: "matmul" },
              { value: "fused_mlp", label: "fused_mlp" },
            ]}
          />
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
          <NumberField label="Max K" value={maxK} onChange={setMaxK} min={64} max={16384} />
          <NumberField label="Max N" value={maxN} onChange={setMaxN} min={64} max={16384} />
          <NumberField label="K steps" value={kSteps} onChange={setKSteps} min={1} max={8} />
          <NumberField label="N steps" value={nSteps} onChange={setNSteps} min={1} max={8} />
          <NumberField label="Reps / point" value={reps} onChange={setReps} min={1} max={100} />
          <div className="flex items-end">
            <button className="btn-primary w-full" disabled={run.loading || !mValues.length} onClick={() => run.run().catch(() => undefined)}>
              {run.loading ? "Profiling…" : "Run sweep"}
            </button>
          </div>
        </div>
        <div className="mt-4">
          <div className="label mb-2">M values</div>
          <div className="flex flex-wrap gap-2">
            {M_CHOICES.map((value) => (
              <button
                key={value}
                onClick={() => toggleM(value)}
                className={`chip font-mono transition ${
                  mValues.includes(value) ? "border-fable-400/40 bg-fable-400/10 text-fable-300" : "hover:border-white/20"
                }`}
              >
                M={value}
              </button>
            ))}
          </div>
        </div>
        <div className="mt-3 flex items-center gap-4">
          <div className="w-56">
            <Toggle label="Gated (fused_mlp)" checked={gated} onChange={setGated} />
          </div>
          {run.loading ? <Spinner label="Creating, verifying and timing each shape" /> : null}
        </div>
        <div className="mt-3"><LoadingError error={run.error} /></div>
      </Panel>

      {result ? (
        <>
          <Panel delay={0.05}>
            <PanelTitle title="M sweep" subtitle={result.note} />
            {mSweep.length ? (
              <div className="h-72 w-full">
                <ResponsiveContainer width="100%" height="100%">
                  <LineChart data={mSweep.map((point) => ({ ...point, label: `M=${point.M}` }))}>
                    <CartesianGrid stroke={chart.grid} vertical={false} />
                    <XAxis dataKey="label" stroke={chart.axis} fontSize={11} tickLine={false} axisLine={false} />
                    <YAxis stroke={chart.axis} fontSize={11} tickLine={false} axisLine={false} unit="ms" width={56} />
                    <Tooltip
                      contentStyle={chart.tooltip}
                    />
                    <Line type="monotone" dataKey="fused_ms" name="FABLE" stroke={chart.candidate} strokeWidth={2} dot={{ r: 3 }} />
                    <Line type="monotone" dataKey="baseline_ms" name="PyTorch" stroke={chart.reference} strokeWidth={1.5} dot={{ r: 2 }} />
                  </LineChart>
                </ResponsiveContainer>
              </div>
            ) : (
              <EmptyState title="No M sweep points" hint="Include at least one M value." />
            )}
          </Panel>

          <Panel delay={0.1}>
            <PanelTitle title="All points" subtitle="Rows with errors are kept visible." />
            <div className="space-y-5">
              {grouped.map((group) => (
                <div key={group.sweep}>
                  <div className="mb-2 flex items-center gap-2">
                    <Badge tone="info">{group.sweep}</Badge>
                    <span className="text-[11px] text-slate-600">{group.rows.length} points</span>
                  </div>
                  <div className="overflow-x-auto">
                    <table className="w-full">
                      <thead>
                        <tr>
                          <th className="table-head pb-2">M</th>
                          <th className="table-head pb-2">K</th>
                          <th className="table-head pb-2">N</th>
                          <th className="table-head pb-2">FABLE</th>
                          <th className="table-head pb-2">PyTorch</th>
                          <th className="table-head pb-2">Speedup</th>
                          <th className="table-head pb-2">Verified</th>
                        </tr>
                      </thead>
                      <tbody>
                        {group.rows.map((point, index) => (
                          <tr key={index}>
                            <td className="table-cell font-mono text-xs">{point.M}</td>
                            <td className="table-cell font-mono text-xs">{point.K}</td>
                            <td className="table-cell font-mono text-xs">{point.N}</td>
                            <td className="table-cell font-mono text-xs">{fmtMs(point.fused_ms)}</td>
                            <td className="table-cell font-mono text-xs">{fmtMs(point.baseline_ms)}</td>
                            <td className="table-cell font-mono text-xs">
                              {point.error ? <span className="text-rose-300">{point.error}</span> : fmtX(point.speedup)}
                            </td>
                            <td className="table-cell">
                              {point.error ? (
                                <Badge tone="bad">error</Badge>
                              ) : (
                                <Badge tone={point.verified ? "good" : "bad"}>{point.verified ? "yes" : "no"}</Badge>
                              )}
                            </td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                </div>
              ))}
            </div>
            <div className="mt-3">
              <Notice tone="info">{result.note}</Notice>
            </div>
          </Panel>
        </>
      ) : (
        <Panel>
          <EmptyState title="No sweep yet" hint="Pick shapes and run a sweep; each point is a real GPU run." icon={<Gauge className="h-6 w-6" />} />
        </Panel>
      )}
    </div>
  );
}
