import { chart } from "../chartTheme";
import { useState } from "react";
import {
  CartesianGrid,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { FlaskConical, SlidersHorizontal, Trophy } from "lucide-react";
import { api, fmtMs, fmtX } from "../api/client";
import type { AutotuneResponse, DType, LabKernel, Strategy } from "../api/types";
import { useAction } from "../hooks/useApi";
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

const STRATEGIES: Array<{ value: Strategy; label: string }> = [
  { value: "grid", label: "Grid — deterministic sweep" },
  { value: "random", label: "Random — seeded sampling" },
  { value: "bayes", label: "Bayesian — GP + expected improvement" },
  { value: "evolutionary", label: "Evolutionary — mutation/selection" },
  { value: "grpo", label: "GRPO — experimental (honest label)" },
];

export default function Autotuning() {
  const [kernel, setKernel] = useState<LabKernel>("fused_mlp");
  const [M, setM] = useState(256);
  const [K, setK] = useState(1024);
  const [H, setH] = useState(2048);
  const [N, setN] = useState(1024);
  const [dtype, setDtype] = useState<DType>("float32");
  const [gated, setGated] = useState(false);
  const [strategy, setStrategy] = useState<Strategy>("grid");
  const [maxCandidates, setMaxCandidates] = useState(12);
  const [seed, setSeed] = useState(0);
  const [result, setResult] = useState<AutotuneResponse | null>(null);

  const run = useAction(async () => {
    const response = await api.post<AutotuneResponse>("/autotune", {
      workload: {
        kernel,
        M,
        K,
        H,
        N,
        dtype,
        activation: "gelu",
        gated,
        warmup: 5,
        reps: 15,
        seed,
      },
      strategy,
      max_candidates: maxCandidates,
      seed,
    });
    setResult(response);
    return response;
  });

  const trials = result?.trials ?? [];
  const valid = trials.filter((trial) => trial.ok && trial.latency_ms !== null);
  const convergence = valid.map((trial, index) => ({
    trial: index + 1,
    latency: trial.latency_ms,
    best: Math.min(...valid.slice(0, index + 1).map((item) => item.latency_ms as number)),
  }));

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-2xl font-semibold tracking-tight text-slate-100">Autotuning Center</h1>
        <p className="mt-1 max-w-3xl text-sm leading-relaxed text-slate-500">
          Every trial is compiled, executed, numerically verified and timed on this GPU. The search
          space is pruned by shared-memory feasibility, and results are cached by shape, dtype,
          activation and device — a cache hit is labelled as such.
        </p>
      </div>

      <div className="grid gap-5 xl:grid-cols-[360px_minmax(0,1fr)]">
        <Panel className="h-fit">
          <PanelTitle title="Search configuration" icon={<SlidersHorizontal className="h-4 w-4" />} />
          <div className="space-y-3">
            <SelectField
              label="Kernel"
              value={kernel}
              onChange={setKernel}
              options={[
                { value: "fused_mlp", label: "fused_mlp" },
                { value: "matmul", label: "matmul" },
                { value: "matmul_gelu", label: "matmul_gelu" },
              ]}
              hint="Autotuning is implemented for GEMM-shaped kernels only."
            />
            <div className="grid grid-cols-2 gap-3">
              <NumberField label="M" value={M} onChange={setM} min={1} max={16384} />
              <NumberField label="K" value={K} onChange={setK} min={1} max={16384} />
              <NumberField label="H" value={H} onChange={setH} min={1} max={16384} />
              <NumberField label="N" value={N} onChange={setN} min={1} max={16384} />
            </div>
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
            <SelectField label="Strategy" value={strategy} onChange={setStrategy} options={STRATEGIES} />
            <div className="grid grid-cols-2 gap-3">
              <NumberField label="Max candidates" value={maxCandidates} onChange={setMaxCandidates} min={1} max={128} />
              <NumberField label="Seed" value={seed} onChange={setSeed} min={0} max={2 ** 31 - 1} />
            </div>
            <button className="btn-primary w-full" disabled={run.loading} onClick={() => run.run().catch(() => undefined)}>
              <FlaskConical className="h-4 w-4" />
              {run.loading ? "Tuning on the selected device…" : "Run autotune"}
            </button>
            <Notice tone="info" title="About GRPO">
              The <code className="font-mono">grpo</code> option is a genuine group-relative policy
              optimisation loop over categorical config choices, implemented as an experiment. It is
              not presented as the canonical GRPO algorithm from RLHF and its results are measured, not
              assumed to be better.
            </Notice>
          </div>
        </Panel>

        <div className="space-y-5">
          {run.loading ? <Spinner label="Compiling and timing configurations (this can take a while)" /> : null}
          <LoadingError error={run.error} />

          {result ? (
            <>
              <Panel>
                <PanelTitle
                  title="Best configuration"
                  icon={<Trophy className="h-4 w-4" />}
                  right={
                    <div className="flex gap-2">
                      {result.cached ? <Badge tone="info">cache hit</Badge> : <Badge tone="good">measured</Badge>}
                      <Badge tone="purple">{result.strategy}</Badge>
                    </div>
                  }
                />
                <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-4">
                  <Stat label="Best latency" value={fmtMs(result.best_latency_ms)} tone="accent" />
                  <Stat label="PyTorch baseline" value={fmtMs(result.baseline_latency_ms)} />
                  <Stat
                    label="Speedup vs PyTorch"
                    value={fmtX(result.speedup)}
                    tone={result.speedup && result.speedup >= 1 ? "good" : "warn"}
                  />
                  <Stat label="Elapsed" value={`${result.elapsed_s.toFixed(1)} s`} hint={`${result.summary.valid}/${result.summary.trials} valid trials`} />
                </div>
                {result.best_config ? (
                  <div className="mt-4 flex flex-wrap gap-1.5">
                    {Object.entries(result.best_config).map(([key, value]) => (
                      <span key={key} className="chip font-mono">{key}={value}</span>
                    ))}
                  </div>
                ) : null}
                {result.strategy_note ? <p className="mt-3 text-xs text-slate-500">{result.strategy_note}</p> : null}
                <div className="mt-3 space-y-2">
                  {result.notes.map((note, index) => (
                    <Notice key={index} tone="info">{note}</Notice>
                  ))}
                </div>
              </Panel>

              <Panel delay={0.05}>
                <PanelTitle title="Convergence" subtitle="Latency per valid trial and the running best." icon={<FlaskConical className="h-4 w-4" />} />
                {convergence.length ? (
                  <div className="h-64 w-full">
                    <ResponsiveContainer width="100%" height="100%">
                      <LineChart data={convergence}>
                        <CartesianGrid stroke={chart.grid} vertical={false} />
                        <XAxis dataKey="trial" stroke={chart.axis} fontSize={11} tickLine={false} axisLine={false} />
                        <YAxis stroke={chart.axis} fontSize={11} tickLine={false} axisLine={false} unit="ms" width={56} />
                        <Tooltip
                          contentStyle={chart.tooltip}
                        />
                        <Line type="monotone" dataKey="latency" name="Trial latency" stroke={chart.series[1]} dot={false} strokeWidth={1.5} />
                        <Line type="monotone" dataKey="best" name="Best so far" stroke={chart.candidate} dot={false} strokeWidth={2} />
                      </LineChart>
                    </ResponsiveContainer>
                  </div>
                ) : (
                  <EmptyState title="No valid trials" hint="All candidate configurations failed correctness or compilation." />
                )}
              </Panel>

              <Panel delay={0.1}>
                <PanelTitle title="Trials" subtitle="Invalid trials remain visible with their error." />
                <div className="max-h-[420px] overflow-auto">
                  <table className="w-full">
                    <thead className="sticky top-0 bg-ink-900/95 backdrop-blur">
                      <tr>
                        <th className="table-head px-2 pb-2">#</th>
                        <th className="table-head pb-2">Config</th>
                        <th className="table-head pb-2">Latency</th>
                        <th className="table-head pb-2">Status</th>
                      </tr>
                    </thead>
                    <tbody>
                      {trials.map((trial, index) => (
                        <tr key={index}>
                          <td className="table-cell px-2 text-xs text-slate-600">{index + 1}</td>
                          <td className="table-cell font-mono text-[11px] text-slate-400">
                            {Object.entries(trial.config)
                              .map(([key, value]) => `${key.replace("BLOCK_", "").replace("num_", "")}=${value}`)
                              .join(" ")}
                          </td>
                          <td className="table-cell font-mono text-xs">{fmtMs(trial.latency_ms)}</td>
                          <td className="table-cell">
                            {trial.ok ? (
                              <Badge tone="good">ok</Badge>
                            ) : (
                              <span className="text-[11px] text-rose-300">{trial.error ?? "failed"}</span>
                            )}
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </Panel>

              {result.training ? (
                <Panel delay={0.15}>
                  <PanelTitle title="Experimental training trace" subtitle="Only present for the experimental GRPO search." />
                  <KeyValue
                    items={Object.entries(result.training).map(([key, value]) => [
                      key,
                      typeof value === "object" ? JSON.stringify(value) : String(value),
                    ])}
                  />
                </Panel>
              ) : null}
            </>
          ) : (
            <Panel>
              <EmptyState
                title="No autotune run yet"
                hint="Choose a kernel and shape, then run a search. The first call also pays Triton compilation time, which is excluded from steady-state latency."
                icon={<Trophy className="h-6 w-6" />}
              />
            </Panel>
          )}
        </div>
      </div>
    </div>
  );
}
