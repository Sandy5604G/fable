import { useEffect, useMemo } from "react";
import { Link, useSearchParams } from "react-router-dom";
import { FlaskConical, GitCompare, ListTree, RefreshCw, ShieldQuestion, Telescope } from "lucide-react";
import { api, fmtMs, fmtX } from "../api/client";
import type { AtlasSearch, CauseStatus, ExperimentRecordResponse, WhyCause, WhyRecord } from "../api/research";
import { dimsLabel } from "../api/research";
import { useApi } from "../hooks/useApi";
import {
  Badge,
  CodeBlock,
  EmptyState,
  KeyValue,
  LoadingError,
  Notice,
  Panel,
  PanelTitle,
  Spinner,
  Stat,
} from "../components/ui";

const STATUS_ORDER: CauseStatus[] = ["verified", "inferred", "suspected", "unknown"];
const STATUS_TONE: Record<CauseStatus, "good" | "info" | "warn" | "neutral"> = {
  verified: "good",
  inferred: "info",
  suspected: "warn",
  unknown: "neutral",
};
const CLASS_TONE: Record<string, "good" | "bad" | "warn" | "neutral"> = {
  candidate_faster: "good",
  candidate_slower: "bad",
  parity: "warn",
  inconclusive: "neutral",
};

const text = (value: unknown): string => {
  if (value === null || value === undefined) return "—";
  return typeof value === "string" ? value : JSON.stringify(value, null, 2);
};

function WhyRecordView({ experimentId }: { experimentId: number }) {
  const record = useApi<ExperimentRecordResponse>(
    () => api.get(`/research/experiments/${experimentId}`),
    [experimentId],
  );
  const measurement = useApi<{ usable: unknown[]; refused: Array<{ experiment_id: number; reason: string }> }>(
    () => api.get("/impact/candidates"),
    [],
  );

  const why = record.data?.why as WhyRecord | { available: false; reason: string } | undefined;
  const refusal = useMemo(() => {
    if (!why || !("available" in why) || why.available !== false) return null;
    return measurement.data?.refused.find((item) => item.experiment_id === experimentId)?.reason ?? why.reason;
  }, [why, measurement.data, experimentId]);

  if (record.loading) return <Spinner label="Assembling the explanation record" />;
  if (record.error) return <LoadingError error={record.error} />;
  if (!why) return null;
  if (refusal) {
    return (
      <Notice tone="warn" title="This run cannot be explained">
        {refusal} Only optimize experiments with a measured baseline have a verdict, causes and evidence.
      </Notice>
    );
  }

  const data = why as WhyRecord;
  const statuses = STATUS_ORDER.filter((status) => (data.causes[status]?.length ?? 0) > 0);
  const tone = CLASS_TONE[data.headline.class ?? ""] ?? "neutral";

  return (
    <div className="space-y-5">
      <div className="grid gap-3 lg:grid-cols-[1.4fr_1fr_1fr_1fr]">
        <div className="glass-soft px-4 py-3">
          <div className="label">Verdict</div>
          <div className="mt-1.5 flex flex-wrap items-center gap-2">
            <Badge tone={tone}>{data.headline.label}</Badge>
            <span className="font-mono text-lg text-slate-100">{fmtX(data.headline.ratio)}</span>
          </div>
          <p className="mt-2 text-xs leading-relaxed text-slate-400">{data.headline.text ?? "No verdict text was recorded."}</p>
        </div>
        <Stat
          label="Baseline"
          value={fmtMs(data.performance.baseline_median_ms)}
          hint="stored steady-state median"
        />
        <Stat
          label="Candidate"
          value={fmtMs(data.performance.candidate_median_ms)}
          hint={data.performance.candidate_strategy ?? "no candidate path"}
          tone={(data.performance.ratio ?? 0) >= 1 ? "good" : "warn"}
        />
        <Stat
          label="Samples"
          value={data.performance.samples_n ?? "unavailable"}
          hint={`p10 ${fmtMs(data.performance.p10_ms)} · p90 ${fmtMs(data.performance.p90_ms)}`}
        />
      </div>

      {data.performance.quality_warnings.length ? (
        <Notice tone="warn" title="Quality warnings">
          {data.performance.quality_warnings.join(" · ")}
        </Notice>
      ) : null}

      <div className="grid gap-5 xl:grid-cols-3">
        <Panel className="xl:col-span-2">
          <PanelTitle
            title="Why"
            icon={<ListTree className="h-4 w-4" />}
            subtitle="Every cause is grouped by status. Verified means the stored evidence supports it; unknown means the store cannot answer."
            right={
              <div className="flex flex-wrap gap-1.5">
                {STATUS_ORDER.map((status) => (
                  <Badge key={status} tone={STATUS_TONE[status]}>
                    {status} {data.causes[status]?.length ?? 0}
                  </Badge>
                ))}
              </div>
            }
          />
          {statuses.length ? (
            <div className="space-y-3">
              {statuses.map((status) =>
                data.causes[status].map((cause) => <CauseCard key={cause.cause_id} cause={cause} />),
              )}
            </div>
          ) : (
            <EmptyState
              title="No causes recorded"
              hint="The explanation engine returned no causes for this experiment; nothing is inferred in the dashboard."
            />
          )}
        </Panel>

        <div className="space-y-5">
          <Panel>
            <PanelTitle
              title="Counter-tests"
              icon={<ShieldQuestion className="h-4 w-4" />}
              subtitle="Proposed checks that would move a cause from suspected to verified."
            />
            <Notice tone="warn" title="None executed">
              Every counter-test below is recorded as not run. FABLE lists what would settle the question; it
              has not performed those experiments.
            </Notice>
            <div className="mt-3 space-y-2">
              {data.counter_tests.length ? (
                data.counter_tests.map((test) => (
                  <div key={test.cause_id} className="glass-soft px-3 py-2.5">
                    <div className="flex items-center justify-between gap-2">
                      <span className="font-mono text-[11px] text-slate-400">
                        {test.cause_id}
                        {test.subject_path ? ` · ${test.subject_path}` : ""}
                      </span>
                      <Badge tone="neutral">not run</Badge>
                    </div>
                    <div className="mt-1 text-xs text-slate-300">{test.description ?? test.kind ?? "—"}</div>
                  </div>
                ))
              ) : (
                <p className="text-xs text-slate-500">No counter-test was proposed for this run.</p>
              )}
            </div>
          </Panel>

          <Panel>
            <PanelTitle title="Data quality" icon={<Telescope className="h-4 w-4" />} subtitle="Labels attached by the store and the explanation engine." />
            <div className="flex flex-wrap gap-1.5">
              <Badge tone={data.data_quality.historical_record ? "info" : "neutral"}>
                {data.data_quality.historical_record ? "historical record" : "not historical"}
              </Badge>
              <Badge tone={data.data_quality.baseline_suspect ? "bad" : "good"}>
                {data.data_quality.baseline_suspect ? "baseline suspect" : "baseline not flagged"}
              </Badge>
              {data.data_quality.flags.map((flag) => (
                <Badge key={flag} tone="warn">
                  {flag}
                </Badge>
              ))}
            </div>
            {data.data_quality.baseline_suspect ? (
              <div className="mt-3">
                <Notice tone="bad" title="Excluded from aggregates">
                  The baseline for this run is flagged suspect, so its ratio is labelled and kept out of default
                  research aggregates.
                </Notice>
              </div>
            ) : null}
            {data.data_quality.baseline_stability ? (
              <div className="mt-3">
                <div className="label mb-1.5">Baseline stability</div>
                <CodeBlock code={text(data.data_quality.baseline_stability)} maxHeight={180} />
              </div>
            ) : null}
          </Panel>
        </div>
      </div>

      <div className="grid gap-5 xl:grid-cols-2">
        <Panel>
          <PanelTitle
            title="Reproducibility"
            icon={<GitCompare className="h-4 w-4" />}
            subtitle="Identifiers copied from the stored run; the dashboard adds none of its own."
          />
          <KeyValue
            items={[
              ["experiment", `#${data.experiment_id}`],
              ["kernel", data.kernel ?? "—"],
              ["dims", dimsLabel(data.reproducibility.dims)],
              ["dtype", data.reproducibility.dtype ?? "—"],
              ["strategy", data.reproducibility.strategy ?? "—"],
              ["hardware", data.reproducibility.hardware_fingerprint ?? "unavailable"],
              ["installation", data.reproducibility.installation_id ?? "unavailable"],
              ["GPU", data.reproducibility.gpu_name ?? "no GPU recorded"],
              ["compute capability", data.reproducibility.compute_capability ?? "—"],
              ["driver", data.reproducibility.driver_version ?? "—"],
              ["torch", data.reproducibility.torch_version ?? "—"],
              ["triton", data.reproducibility.triton_version ?? "—"],
              ["CUDA", data.reproducibility.cuda_version ?? "—"],
              ["created", data.reproducibility.created_at ?? "—"],
              ["first call incl. compilation", fmtMs(data.performance.first_call_ms)],
              ["evidence schemas", data.reproducibility.evidence_schema_versions.join(", ") || "—"],
            ]}
          />
          {data.reproducibility.kernel_source_sha256.length ? (
            <div className="mt-3">
              <div className="label mb-1.5">Kernel source SHA-256</div>
              <CodeBlock code={data.reproducibility.kernel_source_sha256.join("\n")} maxHeight={120} />
            </div>
          ) : null}
          <div className="mt-3">
            <div className="label mb-1.5">Configuration</div>
            <CodeBlock code={JSON.stringify(data.reproducibility.config ?? {}, null, 2)} maxHeight={180} />
          </div>
        </Panel>

        <div className="space-y-5">
          <Panel>
            <PanelTitle
              title="Evidence completeness"
              icon={<FlaskConical className="h-4 w-4" />}
              subtitle="What the stored evidence covers, and what it does not."
            />
            {Object.keys(data.evidence_completeness).length ? (
              <CodeBlock code={text(data.evidence_completeness)} maxHeight={220} />
            ) : (
              <p className="text-xs text-slate-500">The explanation record carries no completeness section.</p>
            )}
          </Panel>

          <Panel>
            <PanelTitle
              title="Prediction evaluations"
              icon={<Telescope className="h-4 w-4" />}
              subtitle="Phase 4 predictions attached to this run through their evaluation."
            />
            {data.prediction_evaluations.length ? (
              <div className="space-y-2">
                {data.prediction_evaluations.map((item) => (
                  <div key={item.prediction_id} className="glass-soft px-3 py-2.5">
                    <div className="flex flex-wrap items-center justify-between gap-2">
                      <span className="font-mono text-[11px] text-slate-400">{item.prediction_id}</span>
                      <div className="flex flex-wrap gap-1.5">
                        <Badge tone="info">{item.predicted_direction ?? "uncertain"}</Badge>
                        {item.agreement ? (
                          <Badge tone={item.agreement === "match" ? "good" : "bad"}>{item.agreement}</Badge>
                        ) : null}
                        <Badge tone={item.temporal === "pre_run" ? "good" : "warn"}>
                          {item.temporal ?? "unclassified"}
                        </Badge>
                      </div>
                    </div>
                    <div className="mt-1 text-[11px] text-slate-500">
                      method {item.method ?? "—"} · confidence {item.confidence ?? "—"}
                      {item.excluded_reason ? ` · excluded: ${item.excluded_reason}` : ""}
                    </div>
                  </div>
                ))}
              </div>
            ) : (
              <p className="text-xs text-slate-500">No evaluated prediction targets this experiment.</p>
            )}
          </Panel>
        </div>
      </div>
    </div>
  );
}

function CauseCard({ cause }: { cause: WhyCause }) {
  const tone = STATUS_TONE[cause.status] ?? "neutral";
  return (
    <div className="glass-soft p-4">
      <div className="flex flex-wrap items-start justify-between gap-2">
        <div>
          <div className="flex items-center gap-2">
            <Badge tone={tone}>{cause.status}</Badge>
            <span className="text-sm font-medium text-slate-200">{cause.title ?? cause.cause_id}</span>
          </div>
          <div className="mt-1 font-mono text-[11px] text-slate-600">
            {cause.cause_id}
            {cause.subject_path ? ` · ${cause.subject_path}` : ""}
          </div>
        </div>
      </div>
      {cause.claim ? <p className="mt-2 text-xs leading-relaxed text-slate-400">{cause.claim}</p> : null}
      {cause.evidence.length ? (
        <ul className="mt-2 space-y-1">
          {cause.evidence.map((item, index) => (
            <li key={index} className="flex gap-2 text-[11px] leading-relaxed text-slate-400">
              <span className="text-slate-600">·</span>
              <span className="whitespace-pre-wrap font-mono">{typeof item === "string" ? item : JSON.stringify(item)}</span>
            </li>
          ))}
        </ul>
      ) : null}
      {cause.calculation ? (
        <div className="mt-2">
          <div className="label mb-1">Calculation</div>
          <CodeBlock code={text(cause.calculation)} maxHeight={140} />
        </div>
      ) : null}
      {cause.missing_evidence.length ? (
        <div className="mt-2 flex flex-wrap gap-1.5">
          {cause.missing_evidence.map((item) => (
            <Badge key={item} tone="warn">
              missing: {item}
            </Badge>
          ))}
        </div>
      ) : null}
      {cause.limitations.length ? (
        <ul className="mt-2 space-y-1">
          {cause.limitations.map((item, index) => (
            <li key={index} className="text-[11px] leading-relaxed text-slate-600">
              limitation: {item}
            </li>
          ))}
        </ul>
      ) : null}
      {cause.counter_test ? (
        <div className="mt-2 flex items-center gap-2 border-t border-white/[0.05] pt-2 text-[11px] text-slate-500">
          <Badge tone="neutral">counter-test not run</Badge>
          <span>{cause.counter_test.description ?? cause.counter_test.kind ?? "—"}</span>
        </div>
      ) : null}
    </div>
  );
}

export default function WhyWonLost() {
  const [search, setSearch] = useSearchParams();
  const atlas = useApi<AtlasSearch>(() => api.get("/research/atlas"), []);
  const choices = useMemo(
    () => (atlas.data?.entries ?? []).filter((entry) => entry.explanation.available === true),
    [atlas.data],
  );
  const requested = Number(search.get("experiment"));
  const selected = Number.isInteger(requested) && requested > 0 ? requested : null;
  const fallback = choices.length ? choices[choices.length - 1].experiment_id : null;

  useEffect(() => {
    if (selected === null && fallback !== null) {
      setSearch({ experiment: String(fallback) }, { replace: true });
    }
  }, [selected, fallback, setSearch]);

  const active = selected ?? fallback;

  return (
    <div className="space-y-6">
      <div className="flex flex-col gap-4 lg:flex-row lg:items-end lg:justify-between">
        <div>
          <h1 className="text-2xl font-semibold tracking-tight text-slate-100">Why It Won or Lost</h1>
          <p className="mt-1 max-w-3xl text-sm leading-relaxed text-slate-500">
            One experiment's verdict, the measured evidence behind it, every cause grouped by how well the
            store supports it, and the counter-tests that would settle the open questions. Read-only: nothing
            on this page writes to the store.
          </p>
        </div>
        <div className="flex flex-wrap items-center gap-2">
          <select
            className="field w-auto font-mono text-xs"
            value={active ?? ""}
            onChange={(event) => setSearch({ experiment: event.target.value })}
          >
            {choices.length === 0 ? <option value="">no explainable experiments</option> : null}
            {choices.map((entry) => (
              <option key={entry.experiment_id} value={entry.experiment_id}>
                #{entry.experiment_id} · {entry.kernel ?? "kernel"} · {dimsLabel(entry.dims)} ·{" "}
                {entry.performance.candidate_strategy ?? "no strategy"}
              </option>
            ))}
          </select>
          <button
            className="btn-ghost"
            onClick={() => {
              atlas.reload();
            }}
          >
            <RefreshCw className="h-4 w-4" /> Refresh
          </button>
        </div>
      </div>

      {atlas.loading ? <Spinner label="Loading explainable experiments" /> : null}
      <LoadingError error={atlas.error} />

      {active === null && !atlas.loading ? (
        <EmptyState
          title="No explainable experiments yet"
          hint="Run an optimize experiment with a measured baseline; the explanation engine then produces a verdict and causes."
        />
      ) : active !== null ? (
        <>
          <div className="flex flex-wrap items-center gap-2 text-xs text-slate-500">
            <Badge tone="info">experiment #{active}</Badge>
            <Link to={`/atlas`} className="hover:text-slate-200">
              open the Atlas
            </Link>
            <span>·</span>
            <Link to={`/history`} className="hover:text-slate-200">
              optimization history
            </Link>
          </div>
          <WhyRecordView experimentId={active} />
        </>
      ) : null}
    </div>
  );
}
