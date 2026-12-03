import { Link } from "react-router-dom";
import { AlertTriangle, ClipboardCheck, LineChart, RefreshCw, Target } from "lucide-react";
import { api } from "../api/client";
import type { PredictionsResponse } from "../api/research";
import { useApi } from "../hooks/useApi";
import {
  Badge,
  EmptyState,
  LoadingError,
  Notice,
  Panel,
  PanelTitle,
  Spinner,
  Stat,
} from "../components/ui";

const TEMPORAL_TONE: Record<string, "good" | "warn" | "bad" | "neutral"> = {
  pre_run: "good",
  post_hoc: "warn",
  timing_unverified: "bad",
};

const pct = (value: number | null | undefined): string =>
  value === null || value === undefined ? "unavailable" : `${(value * 100).toFixed(1)}%`;

const stamp = (value: string | null | undefined): string =>
  value ? new Date(value).toLocaleString() : "—";

export default function PredictionLab() {
  const predictions = useApi<PredictionsResponse>(() => api.get("/research/predictions"), []);
  const data = predictions.data;
  const metrics = data?.metrics;
  const sample = metrics?.sample;

  return (
    <div className="space-y-6">
      <div className="flex flex-col gap-4 lg:flex-row lg:items-end lg:justify-between">
        <div>
          <h1 className="text-2xl font-semibold tracking-tight text-slate-100">Prediction Lab</h1>
          <p className="mt-1 max-w-3xl text-sm leading-relaxed text-slate-500">
            Every prediction is registered before it can be compared with a run, sealed with its rule table, and
            classified as pre-run, post-hoc or timing-unverified at evaluation time. Accuracy is reported only
            from pre-run, scorable predictions; everything else is counted as an exclusion.
          </p>
        </div>
        <button className="btn-ghost" onClick={() => predictions.reload()}>
          <RefreshCw className="h-4 w-4" /> Refresh
        </button>
      </div>

      {predictions.loading ? <Spinner label="Loading prediction records" /> : null}
      <LoadingError error={predictions.error} />

      {data ? (
        <>
          {metrics?.reliability.status === "insufficient_sample" ? (
            <Notice tone="warn" title="Insufficient sample">
              {metrics.reliability.note} Directional accuracy is shown as unavailable rather than as a small
              number that would read like a performance claim.
            </Notice>
          ) : metrics?.reliability.status === "preliminary" ? (
            <Notice tone="info" title="Preliminary sample">
              {metrics.reliability.note}
            </Notice>
          ) : null}

          <div className="grid gap-3 sm:grid-cols-2 xl:grid-cols-5">
            <Stat label="Registered" value={sample?.registered ?? "—"} hint="sealed prediction records" />
            <Stat label="Evaluated" value={sample?.evaluated ?? "—"} hint={`${sample?.unevaluated ?? 0} unevaluated`} />
            <Stat
              label="Pre-run"
              value={sample?.pre_run ?? "—"}
              hint="eligible for directional scoring"
              tone="good"
            />
            <Stat label="Post-hoc" value={sample?.post_hoc ?? "—"} hint="excluded from accuracy" tone="warn" />
            <Stat
              label="Timing unverified"
              value={sample?.timing_unverified ?? "—"}
              hint="excluded from accuracy"
              tone="warn"
            />
          </div>

          <div className="grid gap-5 xl:grid-cols-3">
            <Panel>
              <PanelTitle
                title="Directional accuracy"
                icon={<Target className="h-4 w-4" />}
                subtitle="Pre-run predictions with a resolvable actual direction. Abstentions are not scored."
                right={<Badge tone={metrics?.reliability.status === "insufficient_sample" ? "warn" : "info"}>{metrics?.reliability.status ?? "—"}</Badge>}
              />
              <div className="grid grid-cols-3 gap-2">
                <Stat label="Scored" value={metrics?.direction.scored ?? "—"} />
                <Stat label="Matches" value={metrics?.direction.matches ?? "—"} tone="good" />
                <Stat
                  label="Accuracy"
                  value={metrics?.direction.scored ? pct(metrics?.direction.accuracy) : "unavailable"}
                  tone={metrics?.reliability.status === "insufficient_sample" ? "warn" : "default"}
                />
              </div>
              <p className="mt-3 text-[11px] leading-relaxed text-slate-500">
                {metrics?.direction.abstentions.length ?? 0} abstention(s) predicted “uncertain”;{" "}
                {metrics?.sample.timing_unverified ?? 0} evaluation(s) lacked verified timing.
              </p>
            </Panel>

            <Panel>
              <PanelTitle
                title="Calibration"
                icon={<LineChart className="h-4 w-4" />}
                subtitle="Agreement by stated confidence, over scored predictions only."
              />
              <div className="space-y-2">
                {Object.entries(metrics?.calibration ?? {}).map(([level, bucket]) => (
                  <div key={level} className="glass-soft flex items-center justify-between px-3 py-2">
                    <Badge tone={level === "high" ? "info" : level === "medium" ? "neutral" : "warn"}>{level}</Badge>
                    <span className="font-mono text-xs text-slate-300">
                      {bucket.matches}/{bucket.n} · {bucket.n ? pct(bucket.accuracy) : "no samples"}
                    </span>
                  </div>
                ))}
              </div>
            </Panel>

            <Panel>
              <PanelTitle
                title="Exclusions"
                icon={<AlertTriangle className="h-4 w-4" />}
                subtitle="Why evaluated predictions stay out of the accuracy figure."
              />
              <div className="space-y-1.5">
                {Object.entries(metrics?.exclusions ?? {}).map(([reason, bucket]) => (
                  <div key={reason} className="flex items-center justify-between border-b border-white/[0.04] pb-1 text-xs">
                    <span className="font-mono text-[11px] text-slate-500">{reason}</span>
                    <span className="font-mono text-slate-300">{bucket.n}</span>
                  </div>
                ))}
              </div>
            </Panel>
          </div>

          <Panel>
            <PanelTitle
              title="Registrations"
              icon={<ClipboardCheck className="h-4 w-4" />}
              subtitle="Sealed predictions. A registration is not a result; it becomes one only after evaluation."
            />
            {data.registrations.length ? (
              <div className="overflow-x-auto">
                <table className="w-full">
                  <thead>
                    <tr>
                      <th className="table-head pb-2">Prediction</th>
                      <th className="table-head pb-2">Method</th>
                      <th className="table-head pb-2">Direction</th>
                      <th className="table-head pb-2">Confidence</th>
                      <th className="table-head pb-2">Target</th>
                      <th className="table-head pb-2">Registered</th>
                    </tr>
                  </thead>
                  <tbody>
                    {data.registrations.map((registration) => (
                      <tr key={registration.prediction_id}>
                        <td className="table-cell font-mono text-[11px] text-slate-400">{registration.prediction_id}</td>
                        <td className="table-cell text-xs">{registration.method ?? "—"}</td>
                        <td className="table-cell">
                          <Badge tone={registration.prediction?.predicted_direction === "uncertain" ? "neutral" : "info"}>
                            {registration.prediction?.predicted_direction ?? "—"}
                          </Badge>
                        </td>
                        <td className="table-cell text-xs">{registration.prediction?.confidence ?? "—"}</td>
                        <td className="table-cell font-mono text-[11px] text-slate-500">
                          {registration.prediction?.target
                            ? JSON.stringify(registration.prediction.target)
                            : "—"}
                        </td>
                        <td className="table-cell text-xs text-slate-500">{stamp(registration.registered_at)}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            ) : (
              <EmptyState
                title="No predictions registered"
                hint="Register a prediction from the prediction API before running the experiment it describes."
              />
            )}
          </Panel>

          <Panel>
            <PanelTitle
              title="Evaluations"
              icon={<Target className="h-4 w-4" />}
              subtitle="Each evaluation keeps its temporal classification and, when excluded, the reason."
            />
            {data.evaluations.length ? (
              <div className="overflow-x-auto">
                <table className="w-full">
                  <thead>
                    <tr>
                      <th className="table-head pb-2">Prediction</th>
                      <th className="table-head pb-2">Experiment</th>
                      <th className="table-head pb-2">Predicted</th>
                      <th className="table-head pb-2">Agreement</th>
                      <th className="table-head pb-2">Temporal</th>
                      <th className="table-head pb-2">Excluded</th>
                      <th className="table-head pb-2">Evaluated</th>
                    </tr>
                  </thead>
                  <tbody>
                    {data.evaluations.map((evaluation) => {
                      const agreement = evaluation.direction?.agreement as string | undefined;
                      return (
                        <tr key={evaluation.prediction_id}>
                          <td className="table-cell font-mono text-[11px] text-slate-400">{evaluation.prediction_id}</td>
                          <td className="table-cell text-xs">
                            <Link to={`/why?experiment=${evaluation.experiment_id}`} className="text-fable-300 hover:text-fable-200">
                              #{evaluation.experiment_id}
                            </Link>
                          </td>
                          <td className="table-cell text-xs">{evaluation.predicted_direction ?? "—"}</td>
                          <td className="table-cell">
                            {agreement ? (
                              <Badge tone={agreement === "match" ? "good" : "bad"}>{agreement}</Badge>
                            ) : (
                              <Badge tone="neutral">unscored</Badge>
                            )}
                          </td>
                          <td className="table-cell">
                            <Badge tone={TEMPORAL_TONE[evaluation.temporal_classification ?? ""] ?? "neutral"}>
                              {evaluation.temporal_classification ?? "unclassified"}
                            </Badge>
                          </td>
                          <td className="table-cell text-[11px] text-slate-500">{evaluation.excluded_reason ?? "—"}</td>
                          <td className="table-cell text-xs text-slate-500">{stamp(evaluation.evaluated_at)}</td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>
            ) : (
              <EmptyState
                title="No evaluated predictions"
                hint="An evaluation links a sealed prediction to a stored run; without one there is nothing to score."
              />
            )}
          </Panel>
        </>
      ) : null}
    </div>
  );
}
