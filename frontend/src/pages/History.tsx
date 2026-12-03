import { Fragment, useState } from "react";
import { Link } from "react-router-dom";
import { ChevronDown, Database, RefreshCw } from "lucide-react";
import { api, fmtMs, fmtX } from "../api/client";
import type { Experiment } from "../api/types";
import { useApi } from "../hooks/useApi";
import { Badge, CodeBlock, EmptyState, LoadingError, Panel, PanelTitle, Spinner } from "../components/ui";

export default function History() {
  const history = useApi<{ history: Experiment[] }>(() => api.get("/optimization/history?limit=50"), []);
  const metrics = useApi<Record<string, any>>(() => api.get("/metrics"), []);
  const [open, setOpen] = useState<number | null>(null);

  const entries = history.data?.history ?? [];

  return (
    <div className="space-y-6">
      <div className="flex flex-col gap-3 sm:flex-row sm:items-end sm:justify-between">
        <div>
          <h1 className="text-2xl font-semibold tracking-tight text-slate-100">Optimization History</h1>
          <p className="mt-1 max-w-3xl text-sm leading-relaxed text-slate-500">
            Persistent experiment records from the local SQLite store: workload, chosen configuration,
            correctness, measured latency and the environment snapshot captured at run time.
          </p>
        </div>
        <button className="btn-ghost" onClick={() => { history.reload(); metrics.reload(); }}>
          <RefreshCw className="h-4 w-4" /> Refresh
        </button>
      </div>

      <div className="grid gap-3 sm:grid-cols-3">
        <div className="glass-soft px-4 py-3">
          <div className="label">Stored experiments</div>
          <div className="mt-1 font-mono text-lg text-slate-100">{metrics.data?.experiments ?? "—"}</div>
        </div>
        <div className="glass-soft px-4 py-3">
          <div className="label">Autotune cache</div>
          <div className="mt-1 font-mono text-lg text-slate-100">{metrics.data?.autotune_cache_entries ?? "—"} entries</div>
        </div>
        <div className="glass-soft px-4 py-3">
          <div className="label">Optimizations listed</div>
          <div className="mt-1 font-mono text-lg text-slate-100">{entries.length}</div>
        </div>
      </div>

      <Panel>
        <PanelTitle title="Runs" icon={<Database className="h-4 w-4" />} subtitle="Click a row to inspect the stored payload." />
        {history.loading ? (
          <Spinner label="Loading experiments" />
        ) : entries.length ? (
          <div className="overflow-x-auto">
            <table className="w-full min-w-[840px]">
              <thead>
                <tr>
                  <th className="table-head pb-2">ID</th>
                  <th className="table-head pb-2">Kernel</th>
                  <th className="table-head pb-2">Pattern</th>
                  <th className="table-head pb-2">Mode</th>
                  <th className="table-head pb-2">Strategy</th>
                  <th className="table-head whitespace-nowrap pb-2 text-right">Speedup</th>
                  <th className="table-head pb-2">Verified</th>
                  <th className="table-head whitespace-nowrap pb-2 text-right">When</th>
                  <th className="table-head pb-2" />
                </tr>
              </thead>
              <tbody>
                {entries.map((entry) => (
                  <Fragment key={entry.id}>
                    <tr
                      className="cursor-pointer transition hover:bg-white/[0.03]"
                      onClick={() => setOpen(open === entry.id ? null : entry.id)}
                    >
                      <td className="table-cell text-xs text-slate-600">#{entry.id}</td>
                      <td className="table-cell font-mono text-xs">{entry.kernel ?? "—"}</td>
                      <td className="table-cell font-mono text-[11px] text-slate-500">
                        {(entry.workload?.model_class ?? null) || (entry.workload?.dims ? JSON.stringify(entry.workload.dims) : "—")}
                      </td>
                      <td className="table-cell">
                        {entry.result?.execution_plan_mode ? (
                          <Badge
                            tone={
                              entry.result.execution_plan_mode === "triton_cuda"
                                ? "good"
                                : entry.result.execution_plan_mode === "unsupported"
                                  ? "bad"
                                  : entry.result.execution_plan_mode === "cpu_reference"
                                    ? "warn"
                                    : "info"
                            }
                          >
                            {entry.result.execution_plan_mode}
                          </Badge>
                        ) : (
                          <span className="text-xs text-slate-600">—</span>
                        )}
                      </td>
                      <td className="table-cell text-xs">{entry.strategy ?? "—"}</td>
                      <td className="table-cell text-right font-mono">
                        <span className={(entry.result?.speedup ?? 0) >= 1 ? "text-emerald-300" : "text-amber-300"}>
                          {fmtX(entry.result?.speedup)}
                        </span>
                      </td>
                      <td className="table-cell">
                        {entry.correctness ? (
                          <Badge tone={entry.correctness.allclose ? "good" : "bad"}>
                            {entry.correctness.allclose ? "yes" : "no"}
                          </Badge>
                        ) : (
                          <Badge tone="neutral">not run</Badge>
                        )}
                      </td>
                      <td className="table-cell whitespace-nowrap text-right text-xs text-slate-600">{new Date(entry.created_at).toLocaleString()}</td>
                      <td className="table-cell">
                        <ChevronDown className={`h-3.5 w-3.5 text-slate-600 transition ${open === entry.id ? "rotate-180" : ""}`} />
                      </td>
                    </tr>
                    {open === entry.id ? (
                      <tr>
                        <td colSpan={9} className="border-t border-white/[0.04] bg-ink-950/50 px-3 py-3">
                          <div className="grid gap-3 lg:grid-cols-2">
                            <div>
                              <div className="label mb-1.5">Result</div>
                              <div className="space-y-1 font-mono text-[11px] text-slate-400">
                                <div>baseline median: {fmtMs(entry.result?.baseline_median_ms)}</div>
                                <div>optimized median: {fmtMs(entry.result?.optimized_median_ms)}</div>
                                <div>execution mode: {entry.result?.execution_plan_mode ?? "—"}</div>
                                <div>device: {entry.result?.device ?? "—"}</div>
                                <div>strategy: {entry.result?.execution_strategy ?? "—"}</div>
                                <div>
                                  first call incl. compilation:{" "}
                                  {fmtMs(entry.result?.first_call_ms ?? entry.result?.compile_time_ms)}
                                </div>
                                <div>experiment: #{entry.id}</div>
                                <Link
                                  to={`/why?experiment=${entry.id}`}
                                  className="inline-block pt-1 text-[11px] text-fable-300 hover:text-fable-200"
                                >
                                  Why it won or lost →
                                </Link>
                              </div>
                              {entry.notes ? <p className="mt-2 text-[11px] leading-relaxed text-slate-500">{entry.notes}</p> : null}
                            </div>
                            <div>
                              <div className="label mb-1.5">Config</div>
                              <CodeBlock code={JSON.stringify(entry.config ?? {}, null, 2)} maxHeight={160} />
                            </div>
                          </div>
                        </td>
                      </tr>
                    ) : null}
                  </Fragment>
                ))}
              </tbody>
            </table>
          </div>
        ) : (
          <EmptyState title="No optimization records" hint="Run the optimize pipeline from Compiler Studio to create the first entry." />
        )}
        <div className="mt-3"><LoadingError error={history.error} /></div>
      </Panel>
    </div>
  );
}
