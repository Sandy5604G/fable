import { useEffect, useMemo, useState } from "react";
import {
  ArrowRight,
  CheckCircle2,
  Code2,
  Download,
  GitBranch,
  Play,
  ScanSearch,
  ShieldAlert,
  ShieldCheck,
  Sparkles,
  Workflow,
} from "lucide-react";
import { api, fmtMs, fmtX } from "../api/client";
import type { AnalyzeResponse, DType, ExecutionPlan, OptimizeResponse, TemplateInfo } from "../api/types";
import { useAction, useApi } from "../hooks/useApi";
import { useHardware } from "../hooks/useHardware";
import {
  Badge,
  CodeBlock,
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

type Mode = "template" | "source";

const DECISION_TONE: Record<string, "good" | "warn" | "bad" | "info" | "purple"> = {
  full_fusion: "good",
  block_fusion: "info",
  single_op: "purple",
  no_fusion: "warn",
};

const PLAN_TONE: Record<ExecutionPlan["mode"], "good" | "warn" | "bad" | "info" | "neutral"> = {
  triton_cuda: "good",
  pytorch_cuda: "info",
  analysis_only: "info",
  cpu_reference: "warn",
  unsupported: "bad",
};

export default function Compiler() {
  const templates = useApi<{ templates: TemplateInfo[] }>(() => api.get("/templates"), []);
  const hardware = useHardware(20000);
  const [deviceError, setDeviceError] = useState<unknown>(null);
  const [mode, setMode] = useState<Mode>("template");
  const [templateKey, setTemplateKey] = useState("gelu_mlp");
  const [batch, setBatch] = useState(8);
  const [dtype, setDtype] = useState<DType>("float32");
  const [source, setSource] = useState("");
  const [allowExecute, setAllowExecute] = useState(false);
  const [analysis, setAnalysis] = useState<AnalyzeResponse | null>(null);
  const [optimization, setOptimization] = useState<OptimizeResponse | null>(null);
  const [exported, setExported] = useState<{ filename: string; code?: string } | null>(null);

  const selected = useMemo(
    () => templates.data?.templates?.find((item) => item.key === templateKey),
    [templates.data, templateKey],
  );

  const deviceOptions = useMemo(() => {
    if (!hardware.snapshot) return [];
    const options = [
      { value: "auto", label: "Auto (most free memory)" },
      { value: "cpu", label: "CPU reference (PyTorch)" },
    ];
    for (const device of hardware.snapshot.devices) {
      if (device.status !== "available") continue;
      options.push({ value: device.device_id, label: `${device.name ?? device.device_id} · ${device.device_id}` });
    }
    const requested = hardware.snapshot.selection.requested;
    if (!options.some((option) => option.value === requested)) {
      options.push({ value: requested, label: `${requested} (current)` });
    }
    return options;
  }, [hardware.snapshot]);

  useEffect(() => {
    if (selected && !source) setSource(selected.source);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [selected]);

  const analyze = useAction(async () => {
    const body =
      mode === "template"
        ? { template: { template: templateKey, batch, dtype } }
        : { source };
    const result = await api.post<AnalyzeResponse>("/analyze", body);
    setAnalysis(result);
    setOptimization(null);
    setExported(null);
    return result;
  });

  const optimize = useAction(async () => {
    const result =
      mode === "source"
        ? await api.post<OptimizeResponse>("/optimize/source", {
            source,
            batch,
            dtype,
            confirm_execute: true,
            strategy: "grid",
            max_candidates: 10,
            warmup: 8,
            reps: 30,
            autotune: true,
            benchmark: true,
            verify: true,
            persist: true,
          })
        : await api.post<OptimizeResponse>("/optimize", {
            template: { template: templateKey, batch, dtype },
            strategy: "grid",
            max_candidates: 10,
            warmup: 8,
            reps: 30,
            autotune: true,
            benchmark: true,
            verify: true,
            persist: true,
            background: false,
          });
    setAnalysis(result.analysis);
    setOptimization(result);
    return result;
  });

  const exportKernel = useAction(async () => {
    const result = await api.post<{ filename: string; code: string }>("/export/kernel", {
      template: { template: templateKey, batch, dtype },
      strategy: "grid",
      max_candidates: 6,
    });
    setExported(result);
    return result;
  });

  const plan = analysis?.plan;
  const executionPlan = optimization?.execution_plan ?? analysis?.execution_plan ?? null;
  const original = plan?.graphs?.original ?? [];
  const optimized = plan?.graphs?.optimized ?? [];

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-2xl font-semibold tracking-tight text-slate-100">Compiler Studio</h1>
        <p className="mt-1 max-w-3xl text-sm leading-relaxed text-slate-500">
          Capture a model with PyTorch FX, or analyze source statically with Python's AST — pasted code
          is only executed when you explicitly enable Run. Either way FABLE builds its IR, detects fusion
          patterns and produces an explicit full / block / no-fusion decision with reasons.
        </p>
      </div>

      <div className="grid gap-5 xl:grid-cols-[380px_minmax(0,1fr)]">
        <Panel className="h-fit">
          <PanelTitle title="Input" icon={<Workflow className="h-4 w-4" />} subtitle="FX capture needs a runnable nn.Module; AST analysis does not execute code." />
          <div className="mb-4 grid grid-cols-2 gap-1 rounded-lg border border-white/10 bg-ink-900/60 p-1">
            {(["template", "source"] as Mode[]).map((item) => (
              <button
                key={item}
                onClick={() => setMode(item)}
                className={`rounded-md px-3 py-1.5 text-xs font-medium capitalize transition ${
                  mode === item ? "bg-fable-500/15 text-fable-300" : "text-slate-500 hover:text-slate-300"
                }`}
              >
                {item === "template" ? "Built-in template" : "Paste source (AST)"}
              </button>
            ))}
          </div>

          {mode === "template" ? (
            <div className="space-y-3">
              <SelectField
                label="Template"
                value={templateKey}
                onChange={(value) => {
                  setTemplateKey(value);
                  setSource(templates.data?.templates?.find((t) => t.key === value)?.source ?? "");
                }}
                options={(templates.data?.templates ?? []).map((item) => ({ value: item.key, label: item.label }))}
                hint={selected?.description}
              />
              <div className="grid grid-cols-2 gap-3">
                <NumberField label="Batch (M)" value={batch} onChange={setBatch} min={1} max={4096} />
                <SelectField
                  label="Dtype"
                  value={dtype}
                  onChange={setDtype}
                  options={[
                    { value: "float32", label: "float32" },
                    { value: "float16", label: "float16" },
                    { value: "bfloat16", label: "bfloat16" },
                  ]}
                />
              </div>
              {selected ? (
                <div className="rounded-lg border border-white/[0.06] bg-ink-950/60 p-3">
                  <div className="label mb-1.5">Template dims</div>
                  <div className="font-mono text-xs text-slate-400">
                    {Object.entries(selected.dims).map(([key, value]) => `${key}=${value}`).join("  ")}
                  </div>
                </div>
              ) : null}
            </div>
          ) : (
            <div className="space-y-3">
              <div className="label">Python source</div>
              <textarea
                className="field min-h-[260px] font-mono text-[12px]"
                value={source}
                spellCheck={false}
                onChange={(event) => setSource(event.target.value)}
                placeholder="class MyMLP(torch.nn.Module): ..."
              />
              <div className="grid grid-cols-2 gap-3">
                <NumberField label="Batch (M)" value={batch} onChange={setBatch} min={1} max={4096} />
                <SelectField
                  label="Dtype"
                  value={dtype}
                  onChange={setDtype}
                  options={[
                    { value: "float32", label: "float32" },
                    { value: "float16", label: "float16" },
                    { value: "bfloat16", label: "bfloat16" },
                  ]}
                />
              </div>
              <Notice tone="info">
                Analyze reads the class structure with Python's AST and never runs the pasted code. Enable
                Run below to let Optimize import and execute it for the full compile, verify and benchmark
                pipeline.
              </Notice>
              <label className="flex items-start gap-2 rounded-lg border border-amber-400/20 bg-amber-400/[0.04] p-3 text-xs leading-relaxed text-slate-400">
                <input
                  type="checkbox"
                  checked={allowExecute}
                  onChange={(event) => setAllowExecute(event.target.checked)}
                  className="mt-0.5 h-3.5 w-3.5 accent-fable-500"
                />
                <span>
                  Run this source on the backend. FABLE will import and execute it on this machine — only
                  enable for code you trust. The source must define an <code>nn.Module</code> subclass and a{" "}
                  <code>fable_example_inputs(batch)</code> function returning the tensors to trace.
                </span>
              </label>
            </div>
          )}

          <div className="mt-4 border-t border-white/[0.06] pt-3">
            {hardware.snapshot ? (
              <SelectField
                label="Execution device"
                value={hardware.snapshot.selection.requested}
                onChange={(value) => hardware.selectDevice(value).catch((err) => setDeviceError(err))}
                options={deviceOptions}
                hint={`${hardware.snapshot.selection.reason} · host: ${hardware.snapshot.deployment.execution_host}`}
              />
            ) : (
              <div className="flex items-center justify-between text-xs text-slate-500">
                <span>Execution device</span>
                <Spinner label="probing backend" />
              </div>
            )}
            <div className="mt-2">
              <LoadingError error={deviceError} />
              <LoadingError error={hardware.error} />
            </div>
          </div>

          <div className="mt-4 flex flex-wrap gap-2">
            <button
              className="btn-primary"
              disabled={analyze.loading || (mode === "source" && !source.trim())}
              onClick={() => analyze.run().catch(() => undefined)}
            >
              <ScanSearch className="h-4 w-4" />
              {analyze.loading ? "Analyzing…" : "Analyze"}
            </button>
            <button
              className="btn-ghost"
              disabled={
                !(mode === "template" || (mode === "source" && allowExecute && !!source.trim())) || optimize.loading
              }
              onClick={() => optimize.run().catch(() => undefined)}
              title={
                mode === "template"
                  ? "Run the full optimize pipeline on the selected backend device"
                  : allowExecute
                    ? "Execute the pasted source and run the full optimize pipeline"
                    : "Enable Run this source to optimize pasted code"
              }
            >
              <Play className="h-4 w-4" />
              {optimize.loading ? "Optimizing…" : "Optimize"}
            </button>
          </div>
          {analyze.loading || optimize.loading ? (
            <div className="mt-3">
              <Spinner label={optimize.loading ? "Compiling, verifying and benchmarking on the selected device" : "Capturing and analyzing"} />
            </div>
          ) : null}
          <div className="mt-3 space-y-2">
            <LoadingError error={analyze.error} />
            <LoadingError error={optimize.error} />
          </div>
        </Panel>

        <div className="space-y-5">
          {analysis ? (
            <>
              <Panel delay={0.02}>
                <PanelTitle
                  title="Analysis summary"
                  icon={<GitBranch className="h-4 w-4" />}
                  right={
                    <Badge tone={DECISION_TONE[analysis.summary.decision] ?? "neutral"}>
                      {analysis.summary.decision}
                    </Badge>
                  }
                />
                <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-4">
                  <Stat label="Model" value={analysis.summary.model_class} hint={analysis.summary.source_kind} />
                  <Stat label="Ops" value={analysis.summary.op_count} hint={`${analysis.summary.unsupported_ops} unsupported`} />
                  <Stat label="Pattern" value={analysis.summary.best_pattern ?? "—"} hint={`${analysis.summary.candidate_count} candidates`} />
                  <Stat
                    label="Executable"
                    value={analysis.summary.executable ? "yes" : "no"}
                    tone={analysis.summary.executable ? "good" : "warn"}
                    hint="full-graph Triton execution"
                  />
                </div>
                <div className="mt-4 flex flex-wrap items-center gap-2">
                  {analysis.summary.sequence.map((op, index) => (
                    <span key={`${op}-${index}`} className="flex items-center gap-2">
                      <Badge tone="neutral">{op}</Badge>
                      {index < analysis.summary.sequence.length - 1 ? (
                        <ArrowRight className="h-3 w-3 text-slate-600" />
                      ) : null}
                    </span>
                  ))}
                </div>
                <div className="mt-4">
                  <div className="label mb-2">Reasons</div>
                  <ul className="space-y-1.5">
                    {plan?.reasons.map((reason, index) => (
                      <li key={index} className="flex gap-2 text-xs leading-relaxed text-slate-400">
                        <CheckCircle2 className="mt-0.5 h-3.5 w-3.5 shrink-0 text-fable-400" />
                        {reason}
                      </li>
                    ))}
                  </ul>
                  {plan?.warnings?.length ? (
                    <div className="mt-3 space-y-2">
                      {plan.warnings.map((warning, index) => (
                        <Notice key={index} tone="warn">
                          {warning}
                        </Notice>
                      ))}
                    </div>
                  ) : null}
                </div>
              </Panel>

              {executionPlan ? (
                <Panel delay={0.04}>
                  <PanelTitle
                    title="Execution plan"
                    icon={<ShieldCheck className="h-4 w-4" />}
                    subtitle="Derived from the probed backend of the machine running FABLE. The browser reports no hardware of its own."
                    right={<Badge tone={PLAN_TONE[executionPlan.mode] ?? "neutral"}>{executionPlan.mode}</Badge>}
                  />
                  <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-4">
                    <Stat label="Requested" value={executionPlan.requested_device ?? "auto"} />
                    <Stat label="Selected" value={executionPlan.selected_device ?? "—"} />
                    <Stat label="Backend" value={executionPlan.backend ?? "—"} />
                    <Stat
                      label="Feasible"
                      value={executionPlan.feasible ? "yes" : "no"}
                      tone={executionPlan.feasible ? "good" : "bad"}
                      hint={executionPlan.required_bytes ? `~${(executionPlan.required_bytes / 2 ** 20).toFixed(1)} MiB estimated` : undefined}
                    />
                  </div>
                  <div className="mt-3 flex flex-wrap items-center gap-2">
                    {executionPlan.available_strategies.map((strategy) => (
                      <Badge key={strategy} tone={strategy === executionPlan.mode ? "info" : "neutral"}>
                        {strategy}
                      </Badge>
                    ))}
                    {executionPlan.free_bytes != null ? (
                      <span className="text-[11px] text-slate-500">
                        {executionPlan.free_bytes >= 2 ** 30
                          ? `${(executionPlan.free_bytes / 2 ** 30).toFixed(2)} GiB free`
                          : `${(executionPlan.free_bytes / 2 ** 20).toFixed(0)} MiB free`}
                      </span>
                    ) : null}
                  </div>
                  <div className="mt-3 space-y-2">
                    {executionPlan.reasons.map((reason, index) => (
                      <Notice key={index} tone="good">
                        {reason}
                      </Notice>
                    ))}
                    {executionPlan.warnings.map((warning, index) => (
                      <Notice key={index} tone="warn">
                        {warning}
                      </Notice>
                    ))}
                    {executionPlan.error ? (
                      <Notice tone="bad" title={executionPlan.error.code}>
                        {executionPlan.error.message}
                        {executionPlan.error.fallback ? ` Fallback: ${executionPlan.error.fallback}.` : ""}
                        {executionPlan.error.suggested_action ? ` ${executionPlan.error.suggested_action}` : ""}
                      </Notice>
                    ) : null}
                  </div>
                  {!optimization ? (
                    <p className="mt-3 text-[11px] leading-relaxed text-slate-600">
                      This preview covers analysis only. Press Optimize to compile, auto-tune, verify and benchmark the
                      kernel on the selected device.
                    </p>
                  ) : null}
                </Panel>
              ) : null}

              <Panel delay={0.05}>
                <PanelTitle
                  title="Execution graph"
                  subtitle="Original ops versus the lowered plan. Ops outside a candidate stay explicit."
                  icon={<Workflow className="h-4 w-4" />}
                />
                <div className="grid gap-4 md:grid-cols-2">
                  <div>
                    <div className="label mb-2">Original (FX / AST)</div>
                    <div className="space-y-1.5">
                      {original.map((op: any) => (
                        <div
                          key={op.op_id}
                          className={`flex items-center justify-between rounded-lg border px-3 py-2 text-xs ${
                            op.in_candidate
                              ? "border-fable-400/25 bg-fable-400/[0.06] text-slate-200"
                              : "border-white/[0.06] bg-white/[0.02] text-slate-400"
                          }`}
                        >
                          <span className="font-mono">{op.label}</span>
                          <span className="text-[10px] text-slate-600">
                            {op.shape ? op.shape.join("×") : "—"} · {op.dtype ?? "?"}
                          </span>
                        </div>
                      ))}
                    </div>
                  </div>
                  <div>
                    <div className="label mb-2">Lowered plan</div>
                    <div className="space-y-1.5">
                      {optimized.map((op: any) => (
                        <div
                          key={op.op_id}
                          className={`whitespace-pre-line rounded-lg border px-3 py-2 text-xs ${
                            op.kind === "fused_kernel"
                              ? "border-plasma-400/30 bg-plasma-500/[0.08] font-mono text-plasma-400"
                              : "border-white/[0.06] bg-white/[0.02] text-slate-400"
                          }`}
                        >
                          {op.label}
                        </div>
                      ))}
                    </div>
                  </div>
                </div>
                {plan?.execution ? (
                  <div className="mt-4">
                    <Notice tone={plan.execution.executable ? "good" : "warn"} title="Execution">
                      {plan.execution.reason}
                    </Notice>
                  </div>
                ) : null}
              </Panel>

              {optimization ? (
                <Panel delay={0.08}>
                  <PanelTitle
                    title="Optimization result"
                    icon={<Sparkles className="h-4 w-4" />}
                    right={
                      <Badge tone={optimization.verified ? "good" : "bad"}>
                        {optimization.verified ? "verified" : "not verified"}
                      </Badge>
                    }
                  />
                  {optimization.executed ? (
                    <>
                      <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-4">
                        <Stat
                          label="Measured speedup"
                          value={fmtX(optimization.speedup)}
                          tone={optimization.speedup && optimization.speedup >= 1 ? "good" : "warn"}
                          hint="optimized median / baseline median"
                        />
                        <Stat label="PyTorch median" value={fmtMs(optimization.baseline?.stats.median_ms)} />
                        <Stat label="FABLE median" value={fmtMs(optimization.optimized?.stats.median_ms)} />
                        <Stat
                          label="Strategy"
                          value={optimization.execution_strategy ?? "—"}
                          hint={optimization.best_config ? "best measured config" : undefined}
                        />
                      </div>
                      {optimization.strategies ? (
                        <div className="mt-4">
                          <div className="label mb-2">Verified strategies measured on this device</div>
                          <div className="grid gap-2 sm:grid-cols-2">
                            {Object.entries(optimization.strategies).map(([name, data]) => (
                              <div key={name} className="flex items-center justify-between rounded-lg border border-white/[0.06] bg-white/[0.02] px-3 py-2">
                                <span className="font-mono text-xs text-slate-300">{name}</span>
                                <span className="font-mono text-xs text-slate-400">
                                  {fmtMs(data.median_ms)} · {data.correctness.allclose ? "ok" : "fail"}
                                </span>
                              </div>
                            ))}
                          </div>
                        </div>
                      ) : null}
                      {optimization.correctness ? (
                        <div className="mt-4">
                          <div className="label mb-2">Final correctness (vs PyTorch reference)</div>
                          <KeyValue
                            items={[
                              ["Max abs error", optimization.correctness.max_abs_error],
                              ["Mean abs error", optimization.correctness.mean_abs_error],
                              ["RMSE", optimization.correctness.rmse],
                              ["Cosine similarity", optimization.correctness.cosine_similarity],
                              ["Allclose", optimization.correctness.allclose ? "yes" : "no"],
                              ["Exact equality", optimization.correctness.exact_equal ? "yes" : "no"],
                            ]}
                          />
                        </div>
                      ) : null}
                      <div className="mt-4 flex flex-wrap gap-2">
                        {mode === "template" ? (
                          <button className="btn-ghost" onClick={() => exportKernel.run().catch(() => undefined)}>
                            <Download className="h-4 w-4" /> Export standalone kernel
                          </button>
                        ) : null}
                        {optimization.best_config ? (
                          <Badge tone="info">
                            {Object.entries(optimization.best_config)
                              .map(([key, value]) => `${key}=${value}`)
                              .join("  ")}
                          </Badge>
                        ) : null}
                      </div>
                      <div className="mt-3 space-y-2">
                        {optimization.notes.map((note, index) => (
                          <Notice key={index} tone={note.toLowerCase().includes("slower") ? "warn" : "info"}>
                            {note}
                          </Notice>
                        ))}
                      </div>
                    </>
                  ) : (
                    <Notice tone="warn" title="No measured speedup">
                      {optimization.notes[0] ?? "The plan is not executable as a full graph. Use Kernel Lab for block-level measurements."}
                    </Notice>
                  )}
                  <div className="mt-3">
                    <LoadingError error={exportKernel.error} />
                    {exported ? (
                      <div className="mt-2">
                        <div className="label mb-2">Exported {exported.filename}</div>
                        <CodeBlock code={exported.code ?? ""} maxHeight={320} />
                      </div>
                    ) : null}
                  </div>
                </Panel>
              ) : null}

              <Panel delay={0.1}>
                <PanelTitle
                  title="Captured FX code"
                  subtitle="Emitted by torch.fx symbolic tracing (template path)."
                  icon={<Code2 className="h-4 w-4" />}
                />
                {analysis.capture.fx_code ? (
                  <CodeBlock code={analysis.capture.fx_code} maxHeight={360} />
                ) : (
                  <EmptyState title="No FX code" hint="AST analysis does not trace a module; the IR and source text are shown instead." />
                )}
                {analysis.notes.length ? (
                  <div className="mt-3 space-y-2">
                    {analysis.notes.map((note, index) => (
                      <Notice key={index} tone="info">
                        {note}
                      </Notice>
                    ))}
                  </div>
                ) : null}
              </Panel>
            </>
          ) : (
            <Panel>
              <PanelTitle title="No analysis yet" icon={<ShieldAlert className="h-4 w-4" />} />
              <EmptyState
                title="Choose a template or paste source, then press Analyze"
                hint="The response includes the IR, detected patterns, the compile plan with reasons, and the environment snapshot used for the decision."
                icon={<ScanSearch className="h-6 w-6" />}
              />
            </Panel>
          )}
        </div>
      </div>
    </div>
  );
}
