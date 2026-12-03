import { useState } from "react";
import { Layers, ScanSearch, Sparkles } from "lucide-react";
import { api, fmtBytes } from "../api/client";
import type { AnalyzeResponse, Candidate } from "../api/types";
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
} from "../components/ui";

export default function Fusion() {
  const patterns = useApi<{ patterns: Record<string, any> }>(() => api.get("/patterns"), []);
  const [template, setTemplate] = useState("gelu_mlp");
  const [batch, setBatch] = useState(8);
  const [analysis, setAnalysis] = useState<AnalyzeResponse | null>(null);
  const [selected, setSelected] = useState<Candidate | null>(null);

  const analyze = useAction(async () => {
    const result = await api.post<AnalyzeResponse>("/analyze", { template: { template, batch } });
    setAnalysis(result);
    setSelected(result.patterns.candidates?.[0] ?? null);
    return result;
  });

  const candidates = analysis?.patterns.candidates ?? [];
  const plan = analysis?.plan;
  const traffic = plan?.traffic;
  const occupancy = plan?.occupancy;

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-2xl font-semibold tracking-tight text-slate-100">Fusion Explorer</h1>
        <p className="mt-1 max-w-3xl text-sm leading-relaxed text-slate-500">
          Pattern legality is decided from dataflow, not from a name match: each candidate records the
          ops it covers, whether outputs are graph outputs, tensor shapes and the reasons it is eligible
          or rejected.
        </p>
      </div>

      <Panel>
        <PanelTitle
          title="Inspect candidates"
          icon={<ScanSearch className="h-4 w-4" />}
          subtitle="Run a fresh capture and inspect every detected pattern, including rejected ones."
        />
        <div className="flex flex-wrap items-end gap-3">
          <div className="w-56">
            <SelectField
              label="Template"
              value={template}
              onChange={setTemplate}
              options={[
                { value: "gelu_mlp", label: "GELU MLP" },
                { value: "swiglu_mlp", label: "SwiGLU MLP" },
                { value: "relu_mlp", label: "ReLU MLP" },
                { value: "silu_mlp", label: "SiLU MLP" },
                { value: "transformer_block", label: "Transformer block" },
              ]}
            />
          </div>
          <div className="w-36">
            <NumberField label="Batch" value={batch} onChange={setBatch} min={1} max={4096} />
          </div>
          <button className="btn-primary" disabled={analyze.loading} onClick={() => analyze.run().catch(() => undefined)}>
            <Sparkles className="h-4 w-4" />
            {analyze.loading ? "Detecting…" : "Detect patterns"}
          </button>
        </div>
        {analyze.loading ? <div className="mt-3"><Spinner label="Running FX capture and pattern matching" /></div> : null}
        <div className="mt-3"><LoadingError error={analyze.error} /></div>
      </Panel>

      <div className="grid gap-5 xl:grid-cols-[minmax(0,1.35fr)_minmax(0,1fr)]">
        <Panel delay={0.05}>
          <PanelTitle
            title="Candidates"
            subtitle="Coverage and eligibility come from the real graph."
            icon={<Layers className="h-4 w-4" />}
            right={candidates.length ? <Badge>{candidates.length}</Badge> : undefined}
          />
          {candidates.length ? (
            <div className="overflow-x-auto">
              <table className="w-full">
                <thead>
                  <tr>
                    <th className="table-head pb-2">Pattern</th>
                    <th className="table-head pb-2">Kernel</th>
                    <th className="table-head pb-2">Dims</th>
                    <th className="table-head pb-2">Eligible</th>
                  </tr>
                </thead>
                <tbody>
                  {candidates.map((candidate, index) => (
                    <tr
                      key={`${candidate.pattern}-${index}`}
                      className={`cursor-pointer transition hover:bg-white/[0.03] ${
                        selected === candidate ? "bg-fable-400/[0.05]" : ""
                      }`}
                      onClick={() => setSelected(candidate)}
                    >
                      <td className="table-cell font-mono text-xs">{candidate.pattern}</td>
                      <td className="table-cell text-xs">{candidate.kernel ?? "—"}</td>
                      <td className="table-cell font-mono text-[11px] text-slate-500">
                        {candidate.dims
                          ? `M${candidate.dims.M ?? "?"} K${candidate.dims.K ?? "?"} H${candidate.dims.H ?? "?"} N${candidate.dims.N ?? "?"}`
                          : "—"}
                      </td>
                      <td className="table-cell">
                        <Badge tone={candidate.eligible ? "good" : "warn"}>
                          {candidate.eligible ? "eligible" : "rejected"}
                        </Badge>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          ) : (
            <EmptyState title="No candidates yet" hint="Detect patterns for a template to populate this table." />
          )}

          {selected ? (
            <div className="mt-5 space-y-3">
              <div className="flex flex-wrap items-center gap-2">
                <span className="font-mono text-sm text-slate-200">{selected.label}</span>
                <Badge tone={selected.eligible ? "good" : "bad"}>{selected.eligible ? "eligible" : "rejected"}</Badge>
                {selected.activation ? <Badge tone="info">{selected.activation}</Badge> : null}
                {selected.gated ? <Badge tone="purple">gated</Badge> : null}
              </div>
              <KeyValue
                items={[
                  ["Ops covered", selected.op_ids.join(", ")],
                  ["Dtype", selected.dtype],
                  ["Coverage", selected.coverage_pct !== undefined ? `${selected.coverage_pct.toFixed(0)}%` : "—"],
                  ["Provenance", (selected.provenance ?? []).join(" → ")],
                ]}
              />
              {selected.reasons.length ? (
                <div>
                  <div className="label mb-1.5">Reasons</div>
                  <ul className="space-y-1 text-xs leading-relaxed text-slate-400">
                    {selected.reasons.map((reason, index) => (
                      <li key={index}>• {reason}</li>
                    ))}
                  </ul>
                </div>
              ) : null}
              {selected.warnings?.length ? (
                <div className="space-y-2">
                  {selected.warnings.map((warning, index) => (
                    <Notice key={index} tone="warn">{warning}</Notice>
                  ))}
                </div>
              ) : null}
            </div>
          ) : null}
        </Panel>

        <div className="space-y-5">
          <Panel delay={0.1}>
            <PanelTitle title="Plan comparison" subtitle="The selected plan with traffic and occupancy estimates." />
            {plan ? (
              <div className="space-y-3">
                <div className="flex items-center gap-2">
                  <Badge tone={plan.decision === "full_fusion" ? "good" : plan.decision === "no_fusion" ? "warn" : "info"}>
                    {plan.decision}
                  </Badge>
                  <span className="font-mono text-xs text-slate-500">{plan.candidate?.pattern}</span>
                </div>
                {plan.config ? (
                  <div className="flex flex-wrap gap-1.5">
                    {Object.entries(plan.config).map(([key, value]) => (
                      <span key={key} className="chip font-mono">{key}={value}</span>
                    ))}
                  </div>
                ) : null}
                {traffic?.available ? (
                  <KeyValue
                    items={[
                      ["Unfused bytes", fmtBytes(traffic.unfused?.total_bytes)],
                      ["Fused bytes", fmtBytes(traffic.fused?.total_bytes)],
                      ["Eliminated", fmtBytes(traffic.eliminated_bytes)],
                      ["Hidden tensor", fmtBytes(traffic.hidden_tensor_bytes)],
                      ["Launches", `${traffic.unfused?.launch_count} → ${traffic.fused?.launch_count}`],
                      ["Source", "analytical, not measured"],
                    ]}
                  />
                ) : (
                  <Notice tone="warn">Traffic unavailable for this candidate.</Notice>
                )}
                {occupancy ? (
                  <KeyValue
                    items={[
                      ["SMEM estimate", fmtBytes(occupancy.shared_memory_estimate_bytes)],
                      ["Device limit", fmtBytes(occupancy.shared_memory_limit_bytes)],
                      ["SMEM utilisation", occupancy.shared_memory_utilisation_pct ? `${occupancy.shared_memory_utilisation_pct.toFixed(1)}%` : "—"],
                      ["Registers/thread", occupancy.registers_per_thread ?? "not compiled"],
                      ["Spills", occupancy.register_spills ?? "—"],
                      ["Source", occupancy.measured ? "Triton metadata" : "analytical"],
                    ]}
                  />
                ) : null}
              </div>
            ) : (
              <EmptyState title="No plan" hint="Analyze a graph first." />
            )}
          </Panel>

          <Panel delay={0.15}>
            <PanelTitle
              title="Pattern catalog"
              subtitle="Implemented lowerings. Planned patterns are labelled and never executed."
            />
            {patterns.loading ? (
              <Spinner label="Loading catalog" />
            ) : (
              <div className="space-y-2">
                {Object.entries(patterns.data?.patterns ?? {}).map(([key, value]: [string, any]) => (
                  <div key={key} className="rounded-lg border border-white/[0.06] bg-white/[0.02] px-3 py-2">
                    <div className="flex items-center justify-between gap-3">
                      <span className="font-mono text-xs text-slate-300">{key}</span>
                      <Badge tone={value.status === "implemented" ? "good" : value.status === "planned" ? "warn" : "neutral"}>
                        {value.status ?? "documented"}
                      </Badge>
                    </div>
                    {value.description ? (
                      <p className="mt-1 text-[11px] leading-relaxed text-slate-500">{value.description}</p>
                    ) : null}
                  </div>
                ))}
              </div>
            )}
            <div className="mt-3">
              <LoadingError error={patterns.error} />
            </div>
          </Panel>
        </div>
      </div>
    </div>
  );
}
