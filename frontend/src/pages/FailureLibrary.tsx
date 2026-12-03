import { Link } from "react-router-dom";
import { Archive, AlertTriangle, RefreshCw, ShieldX } from "lucide-react";
import { api, fmtMs, fmtX } from "../api/client";
import type { FailureCatalogue } from "../api/research";
import { useApi } from "../hooks/useApi";
import { Badge, EmptyState, LoadingError, Notice, Panel, PanelTitle, Spinner, Stat } from "../components/ui";

const CATEGORY_HINT: Record<string, string> = {
  candidate_slower: "the candidate strategy did not beat the baseline",
  correctness_failure: "the recorded numerical check failed",
  compilation_failure: "the run reports no executed strategy",
  resource_limitation: "the run could not proceed on this device or configuration",
  unsupported_workload: "no candidate measurement was recorded for the workload",
  insufficient_samples: "fewer than the minimum steady-state samples",
  baseline_anomaly: "the baseline is flagged suspect",
  missing_hardware_evidence: "the run has no hardware fingerprint",
  prediction_mismatch: "a registered prediction disagreed with the outcome",
  inconclusive_explanation: "the evidence supports no clear verdict",
};

export default function FailureLibrary() {
  const failures = useApi<FailureCatalogue>(() => api.get("/research/failures"), []);
  const data = failures.data;
  const categories = Object.entries(data?.by_category ?? {});

  return (
    <div className="space-y-6">
      <div className="flex flex-col gap-4 lg:flex-row lg:items-end lg:justify-between">
        <div>
          <h1 className="text-2xl font-semibold tracking-tight text-slate-100">Failure Library</h1>
          <p className="mt-1 max-w-3xl text-sm leading-relaxed text-slate-500">
            Slow candidates, failed correctness checks, inconclusive explanations and data-quality gaps stay in
            the record. Each category is attached only when the stored evidence supports it, and every
            suggested counter-test is shown as not run.
          </p>
        </div>
        <button className="btn-ghost" onClick={() => failures.reload()}>
          <RefreshCw className="h-4 w-4" /> Refresh
        </button>
      </div>

      {failures.loading ? <Spinner label="Reading failure records" /> : null}
      <LoadingError error={failures.error} />

      {data ? (
        <>
          <div className="grid gap-3 sm:grid-cols-3">
            <Stat label="Failure records" value={data.n} hint="experiments with at least one supported category" tone={data.n ? "warn" : "good"} />
            <Stat label="Categories in use" value={categories.length} hint="of 10 defined categories" />
            <Stat label="Counter-tests executed" value="0" hint="proposals only; none has been run" tone="warn" />
          </div>

          <Panel>
            <PanelTitle
              title="Categories"
              icon={<AlertTriangle className="h-4 w-4" />}
              subtitle="Category → experiment ids. A category with no supporting evidence is never guessed."
            />
            {categories.length ? (
              <div className="grid gap-2 sm:grid-cols-2">
                {categories.map(([category, ids]) => (
                  <div key={category} className="glass-soft px-3 py-2.5">
                    <div className="flex items-center justify-between gap-2">
                      <Badge tone="warn">{category}</Badge>
                      <span className="font-mono text-xs text-slate-400">{ids.length}</span>
                    </div>
                    <p className="mt-1 text-[11px] leading-relaxed text-slate-500">{CATEGORY_HINT[category] ?? "recorded category"}</p>
                    <div className="mt-1.5 flex flex-wrap gap-1.5">
                      {ids.map((id) => (
                        <Link key={id} to={`/why?experiment=${id}`} className="text-[11px] text-fable-300 hover:text-fable-200">
                          #{id}
                        </Link>
                      ))}
                    </div>
                  </div>
                ))}
              </div>
            ) : (
              <EmptyState title="No supported categories" hint="No stored experiment meets a failure category's evidence requirement." />
            )}
          </Panel>

          {data.records.length ? (
            <div className="space-y-4">
              {data.records.map((record) => (
                <Panel key={record.experiment_id}>
                  <PanelTitle
                    title={`Experiment #${record.experiment_id}`}
                    icon={<Archive className="h-4 w-4" />}
                    subtitle={record.categories.map((category) => CATEGORY_HINT[category] ?? category).join(" · ")}
                    right={
                      record.supporting_evidence.explanation_available ? (
                        <Link to={`/why?experiment=${record.experiment_id}`} className="text-[11px] text-fable-300 hover:text-fable-200">
                          Why it won or lost →
                        </Link>
                      ) : null
                    }
                  />
                  <div className="flex flex-wrap gap-1.5">
                    {record.categories.map((category) => (
                      <Badge key={category} tone="warn">
                        {category}
                      </Badge>
                    ))}
                  </div>

                  <div className="mt-3 grid gap-3 lg:grid-cols-2">
                    <div className="glass-soft px-3 py-2.5">
                      <div className="label mb-1.5">Observed</div>
                      <div className="grid grid-cols-2 gap-x-4 gap-y-1 font-mono text-[11px] text-slate-400">
                        <span>baseline</span><span className="text-right">{fmtMs(record.observed.baseline_median_ms)}</span>
                        <span>candidate</span><span className="text-right">{fmtMs(record.observed.candidate_median_ms)}</span>
                        <span>ratio</span><span className="text-right">{fmtX(record.observed.ratio)}</span>
                        <span>correctness</span><span className="text-right">{record.observed.correctness}</span>
                        <span>executed</span><span className="text-right">{record.observed.executed === null ? "unavailable" : String(record.observed.executed)}</span>
                        <span>hardware</span><span className="truncate text-right">{record.observed.hardware_fingerprint ?? "unavailable"}</span>
                      </div>
                      {record.observed.quality_flags.length ? (
                        <div className="mt-1.5 flex flex-wrap gap-1">
                          {record.observed.quality_flags.map((flag) => (
                            <Badge key={flag} tone="warn">{flag}</Badge>
                          ))}
                        </div>
                      ) : null}
                    </div>

                    <div className="glass-soft px-3 py-2.5">
                      <div className="label mb-1.5">Supporting evidence</div>
                      <div className="space-y-1 text-[11px] text-slate-400">
                        <div>explanation: {record.supporting_evidence.explanation_available ? record.supporting_evidence.explanation_verdict ?? "available" : "unavailable"}</div>
                        <div>comparison: {record.supporting_evidence.comparison_class ?? "—"}</div>
                        <div>evidence rows: {record.supporting_evidence.evidence_rows ?? "—"}</div>
                      </div>
                      {Object.keys(record.supporting_evidence.cause_statuses).length ? (
                        <div className="mt-1.5 space-y-0.5">
                          {Object.entries(record.supporting_evidence.cause_statuses).map(([cause, status]) => (
                            <div key={cause} className="flex justify-between gap-2 font-mono text-[10px] text-slate-500">
                              <span className="truncate">{cause}</span>
                              <span>{status}</span>
                            </div>
                          ))}
                        </div>
                      ) : null}
                    </div>
                  </div>

                  {record.missing_evidence.length ? (
                    <div className="mt-3 flex flex-wrap gap-1.5">
                      {record.missing_evidence.map((item) => (
                        <Badge key={item} tone="neutral">missing: {item}</Badge>
                      ))}
                    </div>
                  ) : null}

                  <div className="mt-3">
                    {record.suggested_counter_test ? (
                      <Notice tone="warn" title="Suggested counter-test — not run">
                        <div className="font-mono text-[11px]">
                          {record.suggested_counter_test.cause_id}:{" "}
                          {typeof record.suggested_counter_test.counter_test === "string"
                            ? record.suggested_counter_test.counter_test
                            : JSON.stringify(record.suggested_counter_test.counter_test)}
                        </div>
                      </Notice>
                    ) : (
                      <Notice tone="info" title="No counter-test proposed">
                        The stored record does not identify a check that would separate the candidate
                        explanations.
                      </Notice>
                    )}
                  </div>
                </Panel>
              ))}
            </div>
          ) : (
            <Panel>
              <EmptyState
                title="No failure records"
                icon={<ShieldX className="h-6 w-6" />}
                hint="No stored experiment currently meets a failure category's evidence requirement."
              />
            </Panel>
          )}
        </>
      ) : null}
    </div>
  );
}
