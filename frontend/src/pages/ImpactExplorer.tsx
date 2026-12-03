import { useEffect, useMemo, useState } from "react";
import { Link } from "react-router-dom";
import {
  Activity,
  Calculator,
  Download,
  FileText,
  Gauge,
  Plus,
  RefreshCw,
  Rocket,
  Scale,
  Trash2,
  TrendingUp,
} from "lucide-react";
import { api, fmtMs, fmtX } from "../api/client";
import type { CandidateList, ImpactEnvelope, ImpactReport } from "../api/research";
import { useApi } from "../hooks/useApi";
import {
  Badge,
  CodeBlock,
  EmptyState,
  Field,
  LoadingError,
  Notice,
  Panel,
  PanelTitle,
  Spinner,
  Stat,
} from "../components/ui";

type Tab = "simulate" | "amdahl" | "capacity" | "deployment" | "tradeoff" | "report";

const TABS: Array<{ id: Tab; label: string; icon: typeof Activity }> = [
  { id: "simulate", label: "Workload simulation", icon: Activity },
  { id: "amdahl", label: "Amdahl", icon: Calculator },
  { id: "capacity", label: "Capacity", icon: Gauge },
  { id: "deployment", label: "Model deployment", icon: Rocket },
  { id: "tradeoff", label: "Trade-offs", icon: Scale },
  { id: "report", label: "Report", icon: FileText },
];

const CATEGORY_TONE: Record<string, "good" | "info" | "warn" | "purple" | "neutral"> = {
  measured: "good",
  calculated: "info",
  estimated: "warn",
  hypothetical: "purple",
  unavailable: "neutral",
};

const number = (value: unknown): number | null =>
  typeof value === "number" && Number.isFinite(value) ? value : null;

function download(name: string, content: string, type: string) {
  const blob = new Blob([content], { type });
  const url = URL.createObjectURL(blob);
  const anchor = document.createElement("a");
  anchor.href = url;
  anchor.download = name;
  anchor.click();
  URL.revokeObjectURL(url);
}

function ResultSummary({ envelope }: { envelope: ImpactEnvelope }) {
  const result = envelope.result ?? {};
  if (envelope.kind === "workload_simulation") {
    return (
      <div className="grid gap-2 sm:grid-cols-3">
        <Stat label="Kernel speedup" value={fmtX(number(result.kernel_speedup))} />
        <Stat
          label="Latency change"
          value={number(result.latency_change_pct) === null ? "—" : `${number(result.latency_change_pct)!.toFixed(2)}%`}
          hint="candidate vs baseline"
          tone={(number(result.latency_change_pct) ?? 0) <= 0 ? "good" : "warn"}
        />
        <Stat
          label={(number(result.saved_ms) ?? 0) >= 0 ? "Kernel time saved" : "Kernel time added"}
          value={
            number(result.saved_hours) === null
              ? "—"
              : (number(result.saved_ms) ?? 0) >= 0
                ? `${number(result.saved_hours)!.toFixed(3)} h`
                : fmtMs(number(result.added_ms))
          }
          hint={`${result.total_executions ?? "—"} executions`}
          tone={(number(result.saved_ms) ?? 0) >= 0 ? "good" : "warn"}
        />
      </div>
    );
  }
  if (envelope.kind === "amdahl") {
    const sensitivity = Array.isArray(result.sensitivity) ? result.sensitivity : [];
    return (
      <div className="space-y-3">
        <div className="grid gap-2 sm:grid-cols-3">
          <Stat label="Kernel speedup" value={fmtX(number(result.kernel_speedup))} />
          <Stat label="Overall speedup" value={fmtX(number(result.overall_speedup))} hint="theoretical" />
          <Stat
            label="Overall improvement"
            value={number(result.overall_improvement_pct) === null ? "—" : `${number(result.overall_improvement_pct)!.toFixed(2)}%`}
          />
        </div>
        <div>
          <div className="label mb-1.5">Sensitivity to the optimized fraction</div>
          <div className="grid grid-cols-2 gap-x-6 gap-y-1 font-mono text-[11px] text-slate-400 sm:grid-cols-4">
            {sensitivity.map((point: Record<string, number>) => (
              <div key={point.optimized_fraction} className="flex justify-between border-b border-white/[0.04] pb-0.5">
                <span>p={point.optimized_fraction}</span>
                <span>{fmtX(point.overall_speedup)}</span>
              </div>
            ))}
          </div>
        </div>
      </div>
    );
  }
  if (envelope.kind === "capacity") {
    const capacity = result.capacity ?? {};
    const demand = result.kernel_demand ?? {};
    return (
      <div className="space-y-2">
        <div className="grid gap-2 sm:grid-cols-3">
          <Stat label="ms per request" value={fmtMs(number(demand.candidate_ms_per_request))} hint="candidate" />
          <Stat
            label="Requests / hour before"
            value={number(capacity.requests_per_hour_before) === null ? "unavailable" : number(capacity.requests_per_hour_before)!.toFixed(1)}
            hint="modelled"
          />
          <Stat
            label="Requests / hour after"
            value={number(capacity.requests_per_hour_after) === null ? "unavailable" : number(capacity.requests_per_hour_after)!.toFixed(1)}
            hint="modelled"
          />
        </div>
        {Array.isArray(capacity.missing_inputs) && capacity.missing_inputs.length ? (
          <Notice tone="warn" title="Missing inputs">
            The capacity estimate needs: {capacity.missing_inputs.join(", ")}. The demand figures above are
            arithmetic at 100% utilisation, not deployment throughput.
          </Notice>
        ) : null}
      </div>
    );
  }
  if (envelope.kind === "deployment") {
    const model = result.model ?? {};
    return (
      <div className="grid gap-2 sm:grid-cols-3">
        <Stat label="Kernel speedup" value={fmtX(number(result.kernel?.kernel_speedup))} hint={result.kernel?.evidence_category ?? ""} />
        <Stat
          label="Model latency after"
          value={number(model.model_latency_after_ms) === null ? "unavailable" : fmtMs(number(model.model_latency_after_ms))}
          hint={model.evidence_category ?? "hypothetical"}
        />
        <Stat
          label="Model latency change"
          value={number(model.latency_change_ms) === null ? "—" : fmtMs(number(model.latency_change_ms))}
          tone={(number(model.latency_change_ms) ?? 0) <= 0 ? "good" : "warn"}
        />
      </div>
    );
  }
  if (envelope.kind === "tradeoff") {
    const strategies = (result.strategies ?? {}) as Record<string, any>;
    return (
      <div className="grid gap-2 sm:grid-cols-2">
        {Object.entries(strategies).map(([name, entry]) => (
          <div key={name} className="glass-soft px-3 py-2.5">
            <div className="flex items-center justify-between gap-2">
              <span className="font-mono text-[11px] text-slate-400">{name}</span>
              <Badge tone={entry.regression ? "warn" : "good"}>{fmtX(number(entry.ratio_vs_baseline))}</Badge>
            </div>
            <div className="mt-1 font-mono text-[11px] text-slate-500">
              {fmtMs(number(entry.median_ms))} · n={entry.samples_n ?? "unavailable"} · spread{" "}
              {number(entry.spread_pct) === null ? "—" : `${number(entry.spread_pct)!.toFixed(1)}%`}
            </div>
          </div>
        ))}
      </div>
    );
  }
  return null;
}

function ResultView({
  envelope,
  onAdd,
  added,
}: {
  envelope: ImpactEnvelope;
  onAdd: () => void;
  added: boolean;
}) {
  return (
    <div className="space-y-4">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex flex-wrap items-center gap-1.5">
          <Badge tone={CATEGORY_TONE[envelope.evidence_category] ?? "neutral"}>{envelope.evidence_category}</Badge>
          <Badge tone="info">{envelope.kind}</Badge>
          <span className="font-mono text-[11px] text-slate-600">{envelope.impact_id}</span>
          {envelope.model_version ? <span className="font-mono text-[10px] text-slate-600">{envelope.model_version}</span> : null}
        </div>
        <button className="btn-ghost" onClick={onAdd} disabled={added}>
          <Plus className="h-4 w-4" /> {added ? "In report" : "Add to report"}
        </button>
      </div>

      <ResultSummary envelope={envelope} />

      <div>
        <div className="label mb-1.5">Result</div>
        <CodeBlock code={JSON.stringify(envelope.result, null, 2)} maxHeight={320} />
      </div>

      <div className="grid gap-3 lg:grid-cols-2">
        <div>
          <div className="label mb-1.5">Source measurements</div>
          <CodeBlock code={JSON.stringify(envelope.source_measurements, null, 2)} maxHeight={180} />
        </div>
        <div>
          <div className="label mb-1.5">Assumptions</div>
          <CodeBlock code={JSON.stringify(envelope.assumptions, null, 2)} maxHeight={180} />
        </div>
      </div>

      {envelope.source_experiment_ids.length ? (
        <div className="flex flex-wrap items-center gap-2 text-[11px] text-slate-500">
          <span>source experiments</span>
          {envelope.source_experiment_ids.map((id) => (
            <Link key={id} to={`/why?experiment=${id}`} className="text-fable-300 hover:text-fable-200">
              #{id}
            </Link>
          ))}
        </div>
      ) : (
        <p className="text-[11px] text-slate-500">No stored experiment backs this calculation; inputs were supplied by the caller.</p>
      )}

      {envelope.limitations.length ? (
        <Notice tone="warn" title="Limitations">
          <ul className="space-y-1">
            {envelope.limitations.map((item, index) => (
              <li key={index}>· {item}</li>
            ))}
          </ul>
        </Notice>
      ) : null}
    </div>
  );
}

function OptionalNumber({
  label,
  value,
  onChange,
  placeholder,
  hint,
}: {
  label: string;
  value: string;
  onChange: (value: string) => void;
  placeholder: string;
  hint?: string;
}) {
  return (
    <Field label={label} hint={hint}>
      <input
        className="field font-mono"
        inputMode="decimal"
        placeholder={placeholder}
        value={value}
        onChange={(event) => onChange(event.target.value)}
      />
    </Field>
  );
}

export default function ImpactExplorer() {
  const candidates = useApi<CandidateList>(() => api.get("/impact/candidates"), []);
  const [selectedId, setSelectedId] = useState<number | null>(null);
  const [tab, setTab] = useState<Tab>("simulate");
  const [result, setResult] = useState<ImpactEnvelope | null>(null);
  const [error, setError] = useState<unknown>(null);
  const [running, setRunning] = useState(false);
  const [saved, setSaved] = useState<ImpactEnvelope[]>([]);
  const [report, setReport] = useState<ImpactReport | null>(null);
  const [reporting, setReporting] = useState(false);

  const [executions, setExecutions] = useState(1000);
  const [requests, setRequests] = useState(1000);
  const [fraction, setFraction] = useState("");
  const [utilization, setUtilization] = useState("");
  const [concurrency, setConcurrency] = useState(1);
  const [horizon, setHorizon] = useState(1);
  const [modelLatency, setModelLatency] = useState("");
  const [deployFraction, setDeployFraction] = useState("");
  const [volume, setVolume] = useState("");
  const [batch, setBatch] = useState("");

  const usable = candidates.data?.usable ?? [];

  useEffect(() => {
    if (selectedId === null && usable.length) setSelectedId(usable[0].experiment_id);
  }, [selectedId, usable]);

  const selected = useMemo(
    () => usable.find((item) => item.experiment_id === selectedId) ?? null,
    [usable, selectedId],
  );

  const body = (kind: Tab): Record<string, unknown> | null => {
    if (selectedId === null) return null;
    const common = { experiment_id: selectedId, strategy: selected?.strategy };
    if (kind === "simulate") {
      return {
        ...common,
        executions_per_request: executions,
        requests: requests,
        optimized_fraction: fraction.trim() === "" ? undefined : Number(fraction),
      };
    }
    if (kind === "amdahl") {
      if (fraction.trim() === "") return { __invalid: "optimized_fraction" };
      return { ...common, optimized_fraction: Number(fraction) };
    }
    if (kind === "capacity") {
      return {
        ...common,
        utilization: utilization.trim() === "" ? undefined : Number(utilization),
        concurrency: concurrency,
        horizon_hours: horizon,
      };
    }
    if (kind === "deployment") {
      return {
        ...common,
        model_baseline_ms: modelLatency.trim() === "" ? undefined : Number(modelLatency),
        optimized_fraction: deployFraction.trim() === "" ? undefined : Number(deployFraction),
        request_volume: volume.trim() === "" ? undefined : Number(volume),
        batch_size: batch.trim() === "" ? undefined : Number(batch),
      };
    }
    if (kind === "tradeoff") return { experiment_id: selectedId };
    return null;
  };

  const run = async (kind: Tab) => {
    const payload = body(kind);
    if (!payload) return;
    if ("__invalid" in payload) {
      setResult(null);
      setError(new Error("State the optimized fraction. FABLE does not infer or assume it on your behalf."));
      return;
    }
    setRunning(true);
    setError(null);
    try {
      const envelope = await api.post<ImpactEnvelope>(`/impact/${kind}`, payload);
      setResult(envelope);
    } catch (err) {
      setResult(null);
      setError(err);
    } finally {
      setRunning(false);
    }
  };

  const addToReport = (envelope: ImpactEnvelope) => {
    setSaved((current) =>
      current.some((item) => item.impact_id === envelope.impact_id) ? current : [...current, envelope],
    );
  };

  const buildReport = async () => {
    setReporting(true);
    setError(null);
    try {
      setReport(await api.post<ImpactReport>("/impact/report", { impacts: saved }));
    } catch (err) {
      setReport(null);
      setError(err);
    } finally {
      setReporting(false);
    }
  };

  return (
    <div className="space-y-6">
      <div className="flex flex-col gap-4 lg:flex-row lg:items-end lg:justify-between">
        <div>
          <h1 className="text-2xl font-semibold tracking-tight text-slate-100">Impact Explorer</h1>
          <p className="mt-1 max-w-3xl text-sm leading-relaxed text-slate-500">
            What a measured kernel change could mean for a workload, under assumptions you state. Every result
            carries an evidence category — measured, calculated, estimated, hypothetical or unavailable — plus
            its sources, model version and limitations. The page calls the backend models; it does not
            recalculate them.
          </p>
        </div>
        <button
          className="btn-ghost"
          onClick={() => {
            candidates.reload();
            setResult(null);
            setReport(null);
          }}
        >
          <RefreshCw className="h-4 w-4" /> Refresh
        </button>
      </div>

      {candidates.loading ? <Spinner label="Checking which experiments can feed a projection" /> : null}
      <LoadingError error={candidates.error} />

      <Panel>
        <PanelTitle
          title="Measured source"
          icon={<TrendingUp className="h-4 w-4" />}
          subtitle="Only experiments with a measured baseline, a correct candidate and a trustworthy baseline can feed an impact calculation."
        />
        {usable.length ? (
          <div className="grid gap-3 lg:grid-cols-[minmax(0,1fr)_auto] lg:items-end">
            <Field label="Experiment">
              <select
                className="field font-mono text-xs"
                value={selectedId ?? ""}
                onChange={(event) => {
                  setSelectedId(Number(event.target.value));
                  setResult(null);
                }}
              >
                {usable.map((item) => (
                  <option key={item.experiment_id} value={item.experiment_id}>
                    #{item.experiment_id} · {item.strategy} · {fmtX(item.ratio)} ·{" "}
                    {fmtMs(item.baseline_median_ms)} → {fmtMs(item.candidate_median_ms)}
                  </option>
                ))}
              </select>
            </Field>
            {selected ? (
              <div className="flex flex-wrap gap-1.5 pb-1">
                <Badge tone={selected.ratio >= 1 ? "good" : "warn"}>{fmtX(selected.ratio)}</Badge>
                <Badge tone="neutral">{selected.hardware_fingerprint ?? "no hardware fingerprint"}</Badge>
              </div>
            ) : null}
          </div>
        ) : (
          <EmptyState
            title="No experiment can feed a projection"
            hint="The store needs a run with a measured baseline, an executed candidate strategy, passing correctness and no baseline-suspect flag."
          />
        )}
        {candidates.data?.refused.length ? (
          <div className="mt-3">
            <div className="label mb-1.5">Refused ({candidates.data.refused.length})</div>
            <div className="space-y-1">
              {candidates.data.refused.map((item) => (
                <div key={item.experiment_id} className="flex gap-2 text-[11px] leading-relaxed text-slate-500">
                  <span className="font-mono text-slate-600">#{item.experiment_id}</span>
                  <span>{item.reason}</span>
                </div>
              ))}
            </div>
          </div>
        ) : null}
      </Panel>

      <div className="flex flex-wrap gap-1.5">
        {TABS.map((item) => (
          <button
            key={item.id}
            className={`inline-flex items-center gap-2 rounded-lg border px-3 py-1.5 text-xs transition ${
              tab === item.id
                ? "border-fable-400/30 bg-fable-500/10 text-fable-200"
                : "border-white/10 bg-white/[0.03] text-slate-400 hover:text-slate-200"
            }`}
            onClick={() => {
              setTab(item.id);
              setResult(null);
              setError(null);
            }}
          >
            <item.icon className="h-3.5 w-3.5" />
            {item.label}
          </button>
        ))}
      </div>

      {tab === "report" ? (
        <Panel>
          <PanelTitle
            title="Impact report"
            icon={<FileText className="h-4 w-4" />}
            subtitle="The report is built by the backend from the envelopes you saved in this session; unavailable sections keep their missing inputs."
            right={
              <div className="flex flex-wrap gap-2">
                <button className="btn-ghost" onClick={buildReport} disabled={!saved.length || reporting}>
                  <FileText className="h-4 w-4" /> {reporting ? "Building" : "Build report"}
                </button>
                <button
                  className="btn-ghost"
                  disabled={!report}
                  onClick={() => report && download("fable-impact.json", report.json, "application/json")}
                >
                  <Download className="h-4 w-4" /> JSON
                </button>
                <button
                  className="btn-ghost"
                  disabled={!report}
                  onClick={() => report && download("fable-impact.csv", report.csv, "text/csv")}
                >
                  <Download className="h-4 w-4" /> CSV
                </button>
                <button
                  className="btn-ghost"
                  disabled={!report}
                  onClick={() => report && download("fable-impact.md", report.markdown, "text/markdown")}
                >
                  <Download className="h-4 w-4" /> Markdown
                </button>
              </div>
            }
          />
          {saved.length ? (
            <div className="space-y-1.5">
              {saved.map((item) => (
                <div key={item.impact_id} className="glass-soft flex items-center justify-between gap-2 px-3 py-2">
                  <div className="flex flex-wrap items-center gap-1.5">
                    <Badge tone={CATEGORY_TONE[item.evidence_category] ?? "neutral"}>{item.evidence_category}</Badge>
                    <span className="text-xs text-slate-300">{item.kind}</span>
                    <span className="font-mono text-[10px] text-slate-600">{item.impact_id}</span>
                  </div>
                  <button
                    className="text-slate-500 hover:text-rose-300"
                    onClick={() => {
                      setSaved((current) => current.filter((entry) => entry.impact_id !== item.impact_id));
                      setReport(null);
                    }}
                  >
                    <Trash2 className="h-3.5 w-3.5" />
                  </button>
                </div>
              ))}
            </div>
          ) : (
            <EmptyState
              title="No impacts in the report"
              hint="Run a calculation, then choose “Add to report”. Saved impacts stay in this session only."
            />
          )}
          {report ? (
            <div className="mt-4 space-y-3">
              <div className="flex flex-wrap gap-1.5">
                <Badge tone="info">{report.report.counts?.impacts ?? 0} impacts</Badge>
                {Object.entries(
                  (report.report.counts?.by_evidence_category ?? {}) as Record<string, number>,
                ).map(([category, count]) => (
                  <Badge key={category} tone={CATEGORY_TONE[category] ?? "neutral"}>
                    {category} {count}
                  </Badge>
                ))}
                <Badge tone="neutral">{report.report.schema}</Badge>
              </div>
              <CodeBlock code={report.markdown} maxHeight={420} />
            </div>
          ) : null}
          <div className="mt-3">
            <LoadingError error={error} />
          </div>
        </Panel>
      ) : (
        <div className="grid gap-5 xl:grid-cols-[minmax(0,360px)_minmax(0,1fr)]">
          <Panel>
            <PanelTitle
              title={TABS.find((item) => item.id === tab)?.label ?? "Parameters"}
              icon={<Calculator className="h-4 w-4" />}
              subtitle="Inputs that are not measured stay explicit; leave them empty where the model can report them as unavailable."
            />
            <div className="space-y-3">
              {tab === "simulate" ? (
                <>
                  <OptionalNumber
                    label="Executions per request"
                    value={String(executions)}
                    onChange={(value) => setExecutions(Math.max(1, Number(value) || 1))}
                    placeholder="1"
                  />
                  <OptionalNumber
                    label="Requests"
                    value={String(requests)}
                    onChange={(value) => setRequests(Math.max(1, Number(value) || 1))}
                    placeholder="1"
                  />
                  <OptionalNumber
                    label="Optimized fraction (optional)"
                    value={fraction}
                    onChange={setFraction}
                    placeholder="e.g. 0.2"
                    hint="Leave empty to keep the workload-level effect unavailable."
                  />
                </>
              ) : null}
              {tab === "amdahl" ? (
                <OptionalNumber
                  label="Optimized fraction (required)"
                  value={fraction}
                  onChange={setFraction}
                  placeholder="e.g. 0.2"
                  hint="The share of total time spent in this kernel. FABLE does not infer it."
                />
              ) : null}
              {tab === "capacity" ? (
                <>
                  <OptionalNumber
                    label="GPU utilization (optional)"
                    value={utilization}
                    onChange={setUtilization}
                    placeholder="e.g. 0.6"
                    hint="Between 0 and 1. Without it the capacity estimate is unavailable."
                  />
                  <OptionalNumber
                    label="Concurrency"
                    value={String(concurrency)}
                    onChange={(value) => setConcurrency(Math.max(1, Number(value) || 1))}
                    placeholder="1"
                  />
                  <OptionalNumber
                    label="Horizon (hours)"
                    value={String(horizon)}
                    onChange={(value) => setHorizon(Math.max(0.01, Number(value) || 1))}
                    placeholder="1"
                  />
                </>
              ) : null}
              {tab === "deployment" ? (
                <>
                  <OptionalNumber
                    label="Model baseline latency (ms)"
                    value={modelLatency}
                    onChange={setModelLatency}
                    placeholder="your measurement"
                    hint="FABLE stores no end-to-end model profiling. Without it the model section is unavailable."
                  />
                  <OptionalNumber
                    label="Optimized fraction"
                    value={deployFraction}
                    onChange={setDeployFraction}
                    placeholder="e.g. 0.2"
                  />
                  <OptionalNumber label="Request volume (optional)" value={volume} onChange={setVolume} placeholder="e.g. 1000000" />
                  <OptionalNumber label="Batch size (optional)" value={batch} onChange={setBatch} placeholder="e.g. 32" />
                </>
              ) : null}
              {tab === "tradeoff" ? (
                <p className="text-xs leading-relaxed text-slate-500">
                  The trade-off view uses only the selected experiment: steady-state latency, dispersion,
                  sample counts, correctness, compiled resource metadata and tensor sizes. Memory traffic,
                  bandwidth, power and energy are reported as unavailable because the store does not record
                  them.
                </p>
              ) : null}
            </div>
            <button
              className="btn-primary mt-4 w-full"
              onClick={() => run(tab)}
              disabled={running || selectedId === null}
            >
              {running ? "Calculating" : "Calculate"}
            </button>
            <div className="mt-3">
              <LoadingError error={error} />
            </div>
          </Panel>

          <Panel>
            <PanelTitle
              title="Result"
              icon={<Activity className="h-4 w-4" />}
              subtitle="Shown exactly as the backend returned it, with its evidence category, sources, assumptions and limitations."
            />
            {result ? (
              <ResultView
                envelope={result}
                onAdd={() => addToReport(result)}
                added={saved.some((item) => item.impact_id === result.impact_id)}
              />
            ) : (
              <EmptyState
                title="No result yet"
                hint="Choose a measured experiment, state your assumptions, then calculate. Nothing is projected without a source."
              />
            )}
          </Panel>
        </div>
      )}
    </div>
  );
}
