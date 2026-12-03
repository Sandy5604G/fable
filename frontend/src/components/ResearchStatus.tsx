import { Link } from "react-router-dom";
import { ArrowUpRight, Database, FlaskConical } from "lucide-react";
import { api, fmtX } from "../api/client";
import type { ResearchOverview } from "../api/research";
import { dimsLabel } from "../api/research";
import { useApi } from "../hooks/useApi";
import { Badge, EmptyState, LoadingError, Notice, Panel, PanelTitle, Spinner, Stat } from "./ui";

const VERDICT_TONE: Record<string, "good" | "bad" | "warn" | "neutral"> = {
  candidate_faster: "good",
  candidate_slower: "bad",
  parity: "warn",
  inconclusive: "neutral",
};

export default function ResearchStatus() {
  const research = useApi<ResearchOverview>(() => api.get("/research/overview"), []);
  const data = research.data;
  const cuda = data?.environment.cuda_available === true;

  return (
    <Panel>
      <PanelTitle
        title="Research status"
        icon={<FlaskConical className="h-4 w-4" />}
        subtitle="Read-only counts derived from the experiment store, with the environment and integrity of the store they come from."
        right={
          <Link to="/atlas" className="btn-ghost">
            <Database className="h-4 w-4" /> Open Atlas
          </Link>
        }
      />
      {research.loading ? <Spinner label="Reading the research index" /> : null}
      <LoadingError error={research.error} />

      {data ? (
        <div className="space-y-4">
          <div className="grid gap-3 sm:grid-cols-2 xl:grid-cols-4">
            <Stat label="Experiments" value={data.counts.experiments} hint={`${data.counts.evidence_rows} evidence rows`} />
            <Stat
              label="Explained"
              value={data.counts.explanations_available}
              hint="experiments with a Phase 3 explanation"
              tone={data.counts.explanations_available ? "accent" : "default"}
            />
            <Stat
              label="Predictions evaluated"
              value={data.counts.evaluated_predictions}
              hint={`${data.counts.registered_predictions} registered`}
            />
            <Stat
              label="Hardware groups"
              value={data.hardware_groups}
              hint={data.environment.gpu_name ? `${data.environment.gpu_name}` : "no GPU reported here"}
              tone={cuda ? "good" : "warn"}
            />
          </div>

          <div className="flex flex-wrap items-center gap-1.5">
            <Badge tone={data.store.integrity === "ok" ? "good" : "bad"}>integrity {data.store.integrity}</Badge>
            <Badge tone="neutral">schema {data.store.schema_versions.join(", ") || "—"}</Badge>
            <Badge tone={data.store.orphan_evidence ? "warn" : "good"}>
              {data.store.orphan_evidence} orphan evidence rows
            </Badge>
            <Badge tone={data.store.baseline_suspect_records ? "warn" : "neutral"}>
              {data.store.baseline_suspect_records} baseline-suspect records
            </Badge>
            <Badge tone="neutral">torch {String(data.environment.torch_version ?? "—")}</Badge>
            <Badge tone="neutral">triton {String(data.environment.triton_version ?? "unavailable")}</Badge>
          </div>

          {!cuda ? (
            <Notice tone="warn" title="No CUDA device on this installation">
              The live environment reports <span className="font-mono">cuda_available=false</span>, so no new GPU
              measurements can be produced here. Stored experiments keep their own environment snapshot; their
              hardware fingerprints and GPU names are shown beside each record.
            </Notice>
          ) : null}

          {data.exclusions.baseline_suspect.n || data.exclusions.no_baseline.n ? (
            <div className="grid gap-2 sm:grid-cols-2">
              <div className="glass-soft px-3 py-2.5">
                <div className="label">Baseline suspect — excluded from aggregates</div>
                <div className="mt-1 font-mono text-[11px] text-amber-200">
                  {data.exclusions.baseline_suspect.experiment_ids.map((id) => `#${id}`).join(", ") || "none"}
                </div>
              </div>
              <div className="glass-soft px-3 py-2.5">
                <div className="label">No baseline recorded</div>
                <div className="mt-1 font-mono text-[11px] text-slate-400">
                  {data.exclusions.no_baseline.experiment_ids.map((id) => `#${id}`).join(", ") || "none"}
                </div>
              </div>
            </div>
          ) : null}

          {data.recent.length ? (
            <div className="overflow-x-auto">
              <table className="w-full min-w-[760px]">
                <thead>
                  <tr>
                    <th className="table-head pb-2">ID</th>
                    <th className="table-head pb-2">Kernel</th>
                    <th className="table-head pb-2">Dims</th>
                    <th className="table-head pb-2">Strategy</th>
                    <th className="table-head pb-2">Ratio</th>
                    <th className="table-head pb-2">Verdict</th>
                    <th className="table-head pb-2">Labels</th>
                    <th className="table-head pb-2" />
                  </tr>
                </thead>
                <tbody>
                  {data.recent.map((entry) => (
                    <tr key={entry.experiment_id}>
                      <td className="table-cell text-xs text-slate-600">#{entry.experiment_id}</td>
                      <td className="table-cell font-mono text-xs">{entry.kernel ?? "—"}</td>
                      <td className="table-cell font-mono text-xs">{dimsLabel(entry.dims)}</td>
                      <td className="table-cell font-mono text-[11px]">{entry.strategy ?? "—"}</td>
                      <td className="table-cell font-mono text-xs">
                        <span className={(entry.ratio ?? 1) >= 1 ? "text-emerald-300" : "text-amber-300"}>
                          {fmtX(entry.ratio)}
                        </span>
                      </td>
                      <td className="table-cell">
                        {entry.explanation_available ? (
                          <Badge tone={VERDICT_TONE[entry.explanation_verdict ?? ""] ?? "neutral"}>
                            {entry.explanation_verdict ?? "available"}
                          </Badge>
                        ) : (
                          <Badge tone="neutral">unavailable</Badge>
                        )}
                      </td>
                      <td className="table-cell">
                        <div className="flex flex-wrap gap-1">
                          <Badge tone={entry.correctness === "pass" ? "good" : entry.correctness === "fail" ? "bad" : "neutral"}>
                            {entry.correctness}
                          </Badge>
                          {entry.flag_codes.map((flag) => (
                            <Badge key={flag} tone="warn">
                              {flag}
                            </Badge>
                          ))}
                        </div>
                      </td>
                      <td className="table-cell text-right">
                        {entry.explanation_available ? (
                          <Link
                            to={`/why?experiment=${entry.experiment_id}`}
                            className="inline-flex items-center gap-1 text-[11px] text-fable-300 hover:text-fable-200"
                          >
                            Why <ArrowUpRight className="h-3 w-3" />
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
              title="The store is empty"
              hint="Run an optimization experiment to create the first research record."
            />
          )}

          <div className="flex flex-wrap gap-2 text-[11px]">
            <Link to="/failures" className="text-fable-300 hover:text-fable-200">
              Failure Library
            </Link>
            <span className="text-slate-600">·</span>
            <Link to="/predictions" className="text-fable-300 hover:text-fable-200">
              Prediction Lab
            </Link>
            <span className="text-slate-600">·</span>
            <Link to="/impact" className="text-fable-300 hover:text-fable-200">
              Impact Explorer
            </Link>
          </div>
        </div>
      ) : null}
    </Panel>
  );
}
