import { useMemo, useState } from "react";
import { Link } from "react-router-dom";
import { Database, Filter, RefreshCw, RotateCcw, Search } from "lucide-react";
import { api, fmtMs, fmtX } from "../api/client";
import type { AtlasSearch } from "../api/research";
import { dimsLabel } from "../api/research";
import { useApi } from "../hooks/useApi";
import { Badge, EmptyState, Field, LoadingError, Notice, Panel, PanelTitle, Spinner, Stat } from "../components/ui";

const DIM_FIELDS = [
  { name: "m", label: "M" },
  { name: "k", label: "K" },
  { name: "h", label: "H" },
  { name: "n", label: "N" },
];

const SELECT_FIELDS = [
  { name: "strategy", label: "Strategy", options: ["fused_single", "block_pipeline"] },
  { name: "correctness", label: "Correctness", options: ["pass", "fail", "unavailable"] },
  { name: "quality", label: "Quality", options: ["clean", "flagged"] },
  { name: "dtype", label: "Dtype", options: ["float32", "float16", "bfloat16"] },
];

const VERDICT_TONE: Record<string, "good" | "bad" | "warn" | "neutral"> = {
  candidate_faster: "good",
  candidate_slower: "bad",
  parity: "warn",
  inconclusive: "neutral",
};

type Filters = Record<string, string>;

function queryString(filters: Filters): string {
  const params = new URLSearchParams();
  for (const [name, value] of Object.entries(filters)) {
    if (value.trim() !== "") params.set(name, value.trim());
  }
  return params.toString();
}

export default function Atlas() {
  const [draft, setDraft] = useState<Filters>({});
  const [applied, setApplied] = useState<Filters>({});
  const query = useMemo(() => queryString(applied), [applied]);
  const atlas = useApi<AtlasSearch>(
    () => api.get(`/research/atlas${query ? `?${query}` : ""}`),
    [query],
  );

  const set = (name: string, value: string) => setDraft((current) => ({ ...current, [name]: value }));
  const entries = atlas.data?.entries ?? [];

  return (
    <div className="space-y-6">
      <div className="flex flex-col gap-4 lg:flex-row lg:items-end lg:justify-between">
        <div>
          <h1 className="text-2xl font-semibold tracking-tight text-slate-100">Experiment Atlas</h1>
          <p className="mt-1 max-w-3xl text-sm leading-relaxed text-slate-500">
            Discover stored experiments by workload, configuration, strategy, outcome or quality. The Atlas is a
            filter over the store's index — it never copies records and never hides a flagged baseline; suspect
            runs are labelled and excluded from aggregates.
          </p>
        </div>
        <button
          className="btn-ghost"
          onClick={() => {
            setDraft(applied);
            atlas.reload();
          }}
        >
          <RefreshCw className="h-4 w-4" /> Refresh
        </button>
      </div>

      <div className="grid gap-3 sm:grid-cols-3">
        <Stat label="Matched" value={atlas.data?.n ?? "—"} hint={`of ${atlas.data?.total ?? "—"} stored`} />
        <Stat
          label="Excluded by filter"
          value={atlas.data?.excluded_by_filter ?? "—"}
          hint="stored experiments outside the current filter"
        />
        <Stat
          label="Active filters"
          value={Object.values(applied).filter((value) => value.trim() !== "").length}
          hint="applied to the read-only index"
        />
      </div>

      <Panel>
        <PanelTitle
          title="Filters"
          icon={<Filter className="h-4 w-4" />}
          subtitle="Empty fields are not sent. Only filters exposed by the research index are listed."
          right={
            <div className="flex gap-2">
              <button className="btn-ghost" onClick={() => { setDraft({}); setApplied({}); }}>
                <RotateCcw className="h-4 w-4" /> Reset
              </button>
              <button className="btn-primary" onClick={() => setApplied(draft)}>
                <Search className="h-4 w-4" /> Apply
              </button>
            </div>
          }
        />
        <div className="grid gap-3 sm:grid-cols-2 xl:grid-cols-4">
          {DIM_FIELDS.map((dim) => (
            <Field key={dim.name} label={`${dim.label} (exact)`}>
              <input
                className="field font-mono"
                inputMode="numeric"
                placeholder="any"
                value={draft[dim.name] ?? ""}
                onChange={(event) => set(dim.name, event.target.value)}
              />
            </Field>
          ))}
          <Field label="Kernel">
            <input
              className="field font-mono"
              placeholder="any"
              value={draft.kernel ?? ""}
              onChange={(event) => set("kernel", event.target.value)}
            />
          </Field>
          {SELECT_FIELDS.map((filter) => (
            <Field key={filter.name} label={filter.label}>
              <select
                className="field"
                value={draft[filter.name] ?? ""}
                onChange={(event) => set(filter.name, event.target.value)}
              >
                <option value="">any</option>
                {filter.options.map((option) => (
                  <option key={option} value={option}>
                    {option}
                  </option>
                ))}
              </select>
            </Field>
          ))}
          <Field label="Minimum ratio" hint="baseline ÷ candidate">
            <input
              className="field font-mono"
              inputMode="decimal"
              placeholder="any"
              value={draft.min_ratio ?? ""}
              onChange={(event) => set("min_ratio", event.target.value)}
            />
          </Field>
          <Field label="Maximum ratio">
            <input
              className="field font-mono"
              inputMode="decimal"
              placeholder="any"
              value={draft.max_ratio ?? ""}
              onChange={(event) => set("max_ratio", event.target.value)}
            />
          </Field>
        </div>
      </Panel>

      <Panel>
        <PanelTitle
          title="Experiments"
          icon={<Database className="h-4 w-4" />}
          subtitle="Ratios above 1 mean the candidate was faster. Missing observations are shown as unavailable, never filled in."
        />
        {atlas.loading ? (
          <Spinner label="Filtering the store index" />
        ) : entries.length ? (
          <div className="overflow-x-auto">
            <table className="w-full">
              <thead>
                <tr>
                  <th className="table-head pb-2">ID</th>
                  <th className="table-head pb-2">Kernel</th>
                  <th className="table-head pb-2">Dims</th>
                  <th className="table-head pb-2">Dtype</th>
                  <th className="table-head pb-2">Strategy</th>
                  <th className="table-head pb-2">Baseline</th>
                  <th className="table-head pb-2">Candidate</th>
                  <th className="table-head pb-2">Ratio</th>
                  <th className="table-head pb-2">Correctness</th>
                  <th className="table-head pb-2">Verdict</th>
                  <th className="table-head pb-2">Quality</th>
                  <th className="table-head pb-2" />
                </tr>
              </thead>
              <tbody>
                {entries.map((entry) => (
                  <tr key={entry.experiment_id}>
                    <td className="table-cell text-xs text-slate-600">#{entry.experiment_id}</td>
                    <td className="table-cell font-mono text-xs">{entry.kernel ?? "—"}</td>
                    <td className="table-cell font-mono text-xs">{dimsLabel(entry.dims)}</td>
                    <td className="table-cell font-mono text-[11px] text-slate-500">{entry.dtype ?? "—"}</td>
                    <td className="table-cell font-mono text-[11px]">{entry.performance.candidate_strategy ?? "—"}</td>
                    <td className="table-cell font-mono text-xs">{fmtMs(entry.performance.baseline_median_ms)}</td>
                    <td className="table-cell font-mono text-xs">{fmtMs(entry.performance.candidate_median_ms)}</td>
                    <td className="table-cell font-mono text-xs">
                      <span className={(entry.performance.ratio ?? 1) >= 1 ? "text-emerald-300" : "text-amber-300"}>
                        {fmtX(entry.performance.ratio)}
                      </span>
                    </td>
                    <td className="table-cell">
                      <Badge tone={entry.correctness.status === "pass" ? "good" : entry.correctness.status === "fail" ? "bad" : "neutral"}>
                        {entry.correctness.status}
                      </Badge>
                    </td>
                    <td className="table-cell">
                      {entry.explanation.available ? (
                        <Badge tone={VERDICT_TONE[entry.explanation.verdict ?? ""] ?? "neutral"}>
                          {entry.explanation.verdict ?? "available"}
                        </Badge>
                      ) : (
                        <Badge tone="neutral">unavailable</Badge>
                      )}
                    </td>
                    <td className="table-cell">
                      {entry.flag_codes.length ? (
                        <div className="flex flex-wrap gap-1">
                          {entry.flag_codes.map((flag) => (
                            <Badge key={flag} tone="warn">
                              {flag}
                            </Badge>
                          ))}
                        </div>
                      ) : (
                        <span className="text-[11px] text-slate-600">none</span>
                      )}
                    </td>
                    <td className="table-cell text-right">
                      {entry.explanation.available ? (
                        <Link to={`/why?experiment=${entry.experiment_id}`} className="text-[11px] text-fable-300 hover:text-fable-200">
                          Why →
                        </Link>
                      ) : null}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        ) : (
          <EmptyState
            title="No experiments match"
            hint="Clear a filter or reset the form; the Atlas only shows stored records."
          />
        )}
        <div className="mt-3">
          <LoadingError error={atlas.error} />
        </div>
        <div className="mt-3">
          <Notice tone="info" title="Read-only">
            Search runs against the derived index. Flagged baselines remain discoverable so their exclusion
            can be seen, not assumed.
          </Notice>
        </div>
      </Panel>
    </div>
  );
}
