import { useEffect, useMemo, useState } from "react";
import type { ReactNode } from "react";
import {
  AlertTriangle,
  CheckCircle2,
  Cpu,
  Database,
  Gauge,
  HardDrive,
  HelpCircle,
  MemoryStick,
  Network,
  RefreshCw,
  Server,
  ShieldCheck,
  Sparkles,
  XCircle,
} from "lucide-react";
import { api, fmtBytes } from "../api/client";
import type { DType, ExecutionPlan, HardwareSnapshot } from "../api/types";
import { useHardware } from "../hooks/useHardware";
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

const BACKEND_LABEL: Record<string, string> = {
  triton_cuda: "Triton CUDA kernels",
  pytorch_cuda: "PyTorch CUDA reference",
  pytorch_cpu: "PyTorch CPU reference",
};

const STATUS_TONE: Record<string, "good" | "warn" | "bad" | "neutral"> = {
  available: "good",
  verified: "good",
  installed_untested: "warn",
  unknown: "warn",
  untested: "warn",
  unavailable: "bad",
};

const STATUS_ICON: Record<string, ReactNode> = {
  available: <CheckCircle2 className="h-3 w-3" />,
  verified: <CheckCircle2 className="h-3 w-3" />,
  installed_untested: <AlertTriangle className="h-3 w-3" />,
  unknown: <HelpCircle className="h-3 w-3" />,
  untested: <HelpCircle className="h-3 w-3" />,
  unavailable: <XCircle className="h-3 w-3" />,
};

const PLAN_TONE: Record<string, "good" | "warn" | "bad" | "info" | "neutral"> = {
  triton_cuda: "good",
  pytorch_cuda: "info",
  analysis_only: "info",
  cpu_reference: "warn",
  unsupported: "bad",
};

function UsageBar({ used, total }: { used: number | null | undefined; total: number | null | undefined }) {
  const pct = used != null && total ? Math.min(100, Math.max(0, (used / total) * 100)) : null;
  const tone = pct === null ? "bg-white/10" : pct > 90 ? "bg-rose-400/70" : pct > 75 ? "bg-amber-400/70" : "bg-fable-400/70";
  return (
    <div className="mt-2 h-1.5 w-full overflow-hidden rounded-full bg-white/[0.06]">
      <div className={`h-full rounded-full transition-all ${tone}`} style={{ width: `${pct ?? 0}%` }} />
    </div>
  );
}

function severityIcon(severity: string) {
  if (severity === "error") return <XCircle className="h-4 w-4 text-rose-400" />;
  if (severity === "warning") return <AlertTriangle className="h-4 w-4 text-amber-400" />;
  return <HelpCircle className="h-4 w-4 text-fable-400" />;
}

export default function Hardware() {
  const { snapshot, error, loading, refresh, selectDevice } = useHardware();
  const [selecting, setSelecting] = useState(false);
  const [selectError, setSelectError] = useState<unknown>(null);

  const [m, setM] = useState(128);
  const [k, setK] = useState(1024);
  const [h, setH] = useState(2048);
  const [n, setN] = useState(1024);
  const [dtype, setDtype] = useState<DType>("float32");
  const [gated, setGated] = useState(false);
  const [plan, setPlan] = useState<ExecutionPlan | null>(null);
  const [planError, setPlanError] = useState<unknown>(null);
  const [planBusy, setPlanBusy] = useState(false);

  const selected = useMemo(
    () => snapshot?.devices.find((device) => device.device_id === snapshot.selection.selected_device) ?? null,
    [snapshot],
  );

  const selectionOptions = useMemo(() => {
    const options = [
      { value: "auto", label: "Auto (device with the most free memory)" },
      { value: "cpu", label: "CPU only (PyTorch reference)" },
    ];
    for (const device of snapshot?.devices ?? []) {
      if (device.status !== "available") continue;
      options.push({
        value: device.device_id,
        label: `${device.name ?? device.device_id} · ${device.device_id}`,
      });
    }
    return options;
  }, [snapshot]);

  const previewPlan = async () => {
    setPlanBusy(true);
    try {
      const result = await api.get<ExecutionPlan>(
        `/v1/system/plan?m=${m}&k=${k}&h=${h}&n=${n}&dtype=${dtype}&gated=${gated}`,
      );
      setPlan(result);
      setPlanError(null);
    } catch (err) {
      setPlanError(err);
    } finally {
      setPlanBusy(false);
    }
  };

  useEffect(() => {
    previewPlan();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [snapshot?.selection.selected_device]);

  const changeDevice = async (value: string) => {
    setSelecting(true);
    setSelectError(null);
    try {
      await selectDevice(value);
    } catch (err) {
      setSelectError(err);
    } finally {
      setSelecting(false);
    }
  };

  const backends = snapshot?.capabilities.backends ?? {};
  const precisions = snapshot?.capabilities.precisions ?? {};
  const issues = snapshot?.issues ?? [];
  const memoryPct =
    selected?.free_memory_bytes != null && selected.total_memory_bytes
      ? ((selected.total_memory_bytes - selected.free_memory_bytes) / selected.total_memory_bytes) * 100
      : null;

  return (
    <div className="space-y-6">
      <div className="flex flex-col gap-3 sm:flex-row sm:items-end sm:justify-between">
        <div>
          <h1 className="text-2xl font-semibold tracking-tight text-slate-100">Hardware &amp; Environment</h1>
          <p className="mt-1 max-w-3xl text-sm leading-relaxed text-slate-500">
            Everything on this page describes the <span className="text-slate-300">backend execution machine</span> that
            runs FABLE — never the browser's GPU. Values are probed at request time; fields the runtime does not expose
            stay “—”, they are not estimated.
          </p>
        </div>
        <div className="flex items-center gap-2">
          <button className="btn-ghost" onClick={() => refresh().catch(() => undefined)} disabled={loading}>
            <RefreshCw className={`h-4 w-4 ${loading ? "animate-spin" : ""}`} /> Re-probe
          </button>
          <Badge tone={error ? "bad" : "good"}>{error ? "probe failed" : snapshot ? `schema ${snapshot.schema}` : "connecting"}</Badge>
        </div>
      </div>

      <LoadingError error={error} />
      {loading && !snapshot ? <Spinner label="Probing the backend execution machine" /> : null}

      {snapshot ? (
        <>
          <div className="grid gap-3 sm:grid-cols-2 xl:grid-cols-4">
            <Stat
              label="Execution host"
              value={snapshot.deployment.execution_host}
              hint={`deployment: ${snapshot.deployment.mode}`}
              tone="accent"
            />
            <Stat
              label="Selected device"
              value={snapshot.selection.selected_device}
              hint={`requested: ${snapshot.selection.requested}${snapshot.selection.fallback_used ? " · fallback used" : ""}`}
            />
            <Stat
              label="Triton backend"
              value={backends.triton_cuda?.status ?? "—"}
              tone={backends.triton_cuda?.status === "available" ? "good" : backends.triton_cuda?.status === "untested" ? "warn" : "bad"}
              hint={snapshot.software.triton_version ? `Triton ${snapshot.software.triton_version}` : "not installed"}
            />
            <Stat
              label="Device memory free"
              value={selected?.free_memory_gib != null ? `${selected.free_memory_gib.toFixed(2)} GiB` : "—"}
              hint={selected?.total_memory_gib != null ? `of ${selected.total_memory_gib.toFixed(2)} GiB probed` : "no accelerator selected"}
            />
          </div>

          <div className="grid gap-5 xl:grid-cols-[minmax(0,1.25fr)_minmax(0,1fr)]">
            <div className="space-y-5">
              <Panel delay={0.02}>
                <PanelTitle
                  title="Device selection"
                  icon={<Network className="h-4 w-4" />}
                  subtitle="Only devices that were probed can be selected. The choice applies to subsequent compiler, kernel and benchmark calls."
                  right={<Badge tone={selecting ? "info" : "neutral"}>{selecting ? "applying" : "runtime override"}</Badge>}
                />
                <div className="grid gap-3 sm:grid-cols-[minmax(0,1fr)_auto] sm:items-end">
                  <SelectField
                    label="Execution device"
                    value={snapshot.selection.requested}
                    onChange={(value) => changeDevice(value).catch(() => undefined)}
                    options={selectionOptions}
                    disabled={selecting}
                    hint={snapshot.selection.reason}
                  />
                  <button className="btn-ghost mb-5" disabled={selecting} onClick={() => changeDevice("auto").catch(() => undefined)}>
                    Reset to auto
                  </button>
                </div>
                <LoadingError error={selectError} />
                <div className="mt-2 space-y-2">
                  {snapshot.devices.length ? (
                    snapshot.devices.map((device) => (
                      <div
                        key={device.device_id}
                        className={`rounded-lg border px-3 py-2.5 ${
                          device.device_id === snapshot.selection.selected_device
                            ? "border-fable-400/30 bg-fable-400/[0.06]"
                            : "border-white/[0.06] bg-white/[0.02]"
                        }`}
                      >
                        <div className="flex flex-wrap items-center justify-between gap-2">
                          <div className="flex items-center gap-2">
                            <Cpu className="h-4 w-4 text-slate-500" />
                            <span className="font-mono text-xs text-slate-200">{device.device_id}</span>
                            <span className="text-xs text-slate-400">{device.name ?? "name not exposed"}</span>
                          </div>
                          <div className="flex items-center gap-1.5">
                            <Badge tone={device.status === "available" ? "good" : "bad"}>{device.status}</Badge>
                            <Badge tone={STATUS_TONE[device.triton_status] ?? "neutral"}>{device.triton_status}</Badge>
                          </div>
                        </div>
                        <div className="mt-1.5 flex flex-wrap gap-x-4 gap-y-1 text-[11px] text-slate-500">
                          <span>vendor: {device.vendor ?? "—"}</span>
                          <span>arch: {device.architecture ?? "—"}</span>
                          <span>CC: {device.compute_capability ?? "—"}</span>
                          <span>mem: {fmtBytes(device.total_memory_bytes)}</span>
                          <span>precisions: {device.supported_precisions.join(", ") || "—"}</span>
                        </div>
                        {device.notes.length ? (
                          <div className="mt-1 text-[11px] leading-relaxed text-slate-600">{device.notes.join(" · ")}</div>
                        ) : null}
                      </div>
                    ))
                  ) : (
                    <EmptyState
                      title="No accelerator detected"
                      hint="No CUDA device answered at probe time. Analysis and PyTorch CPU reference execution remain available."
                      icon={<Cpu className="h-6 w-6" />}
                    />
                  )}
                </div>
              </Panel>

              <Panel delay={0.04}>
                <PanelTitle
                  title="Backend availability"
                  icon={<ShieldCheck className="h-4 w-4" />}
                  subtitle="A backend is only “available” when the runtime probes required components. Vendor support is never assumed from a device name."
                />
                <div className="space-y-2">
                  {Object.entries(backends).map(([name, backend]) => (
                    <div key={name} className="rounded-lg border border-white/[0.06] bg-white/[0.02] px-3 py-2.5">
                      <div className="flex flex-wrap items-center justify-between gap-2">
                        <span className="text-xs font-medium text-slate-200">{BACKEND_LABEL[name] ?? name}</span>
                        <Badge tone={STATUS_TONE[backend.status] ?? "neutral"}>
                          {STATUS_ICON[backend.status] ?? <HelpCircle className="h-3 w-3" />}
                          {backend.status}
                        </Badge>
                      </div>
                      {backend.reason ? <p className="mt-1 text-[11px] leading-relaxed text-slate-500">{backend.reason}</p> : null}
                      {backend.compilation && backend.compilation !== backend.status ? (
                        <p className="mt-0.5 font-mono text-[10px] text-slate-600">compilation: {backend.compilation}</p>
                      ) : null}
                    </div>
                  ))}
                </div>
              </Panel>

              <Panel delay={0.06}>
                <PanelTitle
                  title="Precision compatibility"
                  icon={<Gauge className="h-4 w-4" />}
                  subtitle="Probed per device with tiny real operations. “no” means the runtime reported no support; it is never converted silently."
                />
                <div className="overflow-x-auto">
                  <table className="w-full text-left text-xs">
                    <thead>
                      <tr className="text-[10px] uppercase tracking-[0.14em] text-slate-600">
                        <th className="pb-2 font-medium">dtype</th>
                        <th className="pb-2 text-center font-medium">CUDA devices</th>
                        <th className="pb-2 text-center font-medium">CPU</th>
                      </tr>
                    </thead>
                    <tbody>
                      {Object.entries(precisions).map(([name, support]) => (
                        <tr key={name} className="border-t border-white/[0.05]">
                          <td className="py-2 font-mono text-slate-300">{name}</td>
                          <td className="py-2 text-center">
                            {support.cuda ? <Badge tone="good">supported</Badge> : <Badge tone="bad">no</Badge>}
                          </td>
                          <td className="py-2 text-center">
                            {support.cpu ? <Badge tone="good">supported</Badge> : <Badge tone="bad">no</Badge>}
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </Panel>
            </div>

            <div className="space-y-5">
              <Panel delay={0.03}>
                <PanelTitle title="Memory" icon={<MemoryStick className="h-4 w-4" />} subtitle="Free memory is re-read on every probe; capacity is device-reported." />
                <div className="space-y-4">
                  <div>
                    <div className="flex items-baseline justify-between">
                      <span className="label">Selected device</span>
                      <span className="font-mono text-xs text-slate-300">
                        {fmtBytes(selected?.free_memory_bytes)} free / {fmtBytes(selected?.total_memory_bytes)}
                      </span>
                    </div>
                    <UsageBar used={selected ? (selected.total_memory_bytes ?? 0) - (selected.free_memory_bytes ?? 0) : null} total={selected?.total_memory_bytes} />
                    <div className="mt-1 text-[11px] text-slate-600">
                      {memoryPct !== null ? `${memoryPct.toFixed(1)}% used` : "usage unknown — the runtime did not expose free memory"}
                    </div>
                  </div>
                  <div>
                    <div className="flex items-baseline justify-between">
                      <span className="label">CPU RAM</span>
                      <span className="font-mono text-xs text-slate-300">
                        {fmtBytes(snapshot.cpu.available_memory_bytes)} available / {fmtBytes(snapshot.cpu.total_memory_bytes)}
                      </span>
                    </div>
                    <UsageBar
                      used={
                        snapshot.cpu.available_memory_bytes != null && snapshot.cpu.total_memory_bytes != null
                          ? snapshot.cpu.total_memory_bytes - snapshot.cpu.available_memory_bytes
                          : null
                      }
                      total={snapshot.cpu.total_memory_bytes}
                    />
                    <div className="mt-1 text-[11px] text-slate-600">
                      {snapshot.cpu.name ?? "CPU name not exposed"} · {snapshot.cpu.logical_cores ?? "—"} logical cores
                    </div>
                  </div>
                  <div className="rounded-lg border border-white/[0.06] bg-white/[0.02] px-3 py-2 text-[11px] leading-relaxed text-slate-500">
                    Allocations are only attempted when the estimate fits the configured safety fraction of free memory.
                    Workload size is never silently reduced.
                  </div>
                </div>
              </Panel>

              <Panel delay={0.05}>
                <PanelTitle
                  title="Workload compatibility preview"
                  icon={<Sparkles className="h-4 w-4" />}
                  subtitle="Analytical memory estimate + capability check for one MLP call. Nothing is executed."
                  right={
                    plan ? (
                      <Badge tone={PLAN_TONE[plan.mode] ?? "neutral"}>{plan.mode}</Badge>
                    ) : undefined
                  }
                />
                <div className="grid grid-cols-2 gap-3">
                  <NumberField label="M / batch" value={m} onChange={setM} min={1} max={1_000_000} />
                  <NumberField label="K" value={k} onChange={setK} min={1} max={65_536} />
                  <NumberField label="H" value={h} onChange={setH} min={1} max={65_536} />
                  <NumberField label="N" value={n} onChange={setN} min={1} max={65_536} />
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
                  <SelectField
                    label="Gate"
                    value={gated ? "gated" : "plain"}
                    onChange={(value) => setGated(value === "gated")}
                    options={[
                      { value: "plain", label: "single linear" },
                      { value: "gated", label: "gated (SwiGLU/GEGLU)" },
                    ]}
                  />
                </div>
                <div className="mt-3 flex items-center gap-2">
                  <button className="btn-ghost" onClick={() => previewPlan().catch(() => undefined)} disabled={planBusy}>
                    <Gauge className="h-4 w-4" /> {planBusy ? "Checking…" : "Preview plan"}
                  </button>
                  {plan ? (
                    <span className="text-[11px] text-slate-500">
                      ~{fmtBytes(plan.required_bytes)} estimated · {plan.feasible ? "feasible" : "not feasible"}
                    </span>
                  ) : null}
                </div>
                <LoadingError error={planError} />
                {plan ? (
                  <div className="mt-3 space-y-2">
                    <div className="flex flex-wrap gap-1.5">
                      {plan.available_strategies.map((strategy) => (
                        <Badge key={strategy} tone={strategy === plan.mode ? "info" : "neutral"}>
                          {strategy}
                        </Badge>
                      ))}
                    </div>
                    {plan.reasons.map((reason, index) => (
                      <Notice key={index} tone="info">
                        {reason}
                      </Notice>
                    ))}
                    {plan.warnings.map((warning, index) => (
                      <Notice key={index} tone="warn">
                        {warning}
                      </Notice>
                    ))}
                    {plan.error ? (
                      <Notice tone="bad" title={`${plan.error.code}`}>
                        {plan.error.message}
                        {plan.error.fallback ? ` Fallback: ${plan.error.fallback}.` : ""}
                        {plan.error.suggested_action ? ` ${plan.error.suggested_action}` : ""}
                      </Notice>
                    ) : null}
                    <div className="grid grid-cols-2 gap-3 pt-1">
                      <div className="text-[11px] text-slate-500">
                        required: <span className="font-mono text-slate-300">{fmtBytes(plan.required_bytes)}</span>
                      </div>
                      <div className="text-[11px] text-slate-500">
                        free: <span className="font-mono text-slate-300">{fmtBytes(plan.free_bytes)}</span>
                      </div>
                    </div>
                  </div>
                ) : null}
              </Panel>

              <Panel delay={0.07}>
                <PanelTitle title="Diagnostics" icon={<Database className="h-4 w-4" />} subtitle="Probe findings and environment notes." />
                <div className="space-y-2">
                  {issues.length ? (
                    issues.map((issue) => (
                      <div key={issue.code} className="flex gap-2.5 rounded-lg border border-white/[0.06] bg-white/[0.02] px-3 py-2.5">
                        <div className="mt-0.5 shrink-0">{severityIcon(issue.severity)}</div>
                        <div>
                          <div className="flex flex-wrap items-center gap-2">
                            <span className="font-mono text-[11px] text-slate-400">{issue.code}</span>
                            <Badge tone={issue.severity === "error" ? "bad" : issue.severity === "warning" ? "warn" : "info"}>
                              {issue.severity}
                            </Badge>
                          </div>
                          <p className="mt-0.5 text-[11px] leading-relaxed text-slate-400">{issue.message}</p>
                        </div>
                      </div>
                    ))
                  ) : (
                    <Notice tone="good" title="No issues reported">
                      The probe did not find problems. This is not a guarantee for untested backends or unmeasured workloads.
                    </Notice>
                  )}
                  {snapshot.notes.map((note, index) => (
                    <p key={index} className="text-[11px] leading-relaxed text-slate-600">
                      {note}
                    </p>
                  ))}
                </div>
              </Panel>
            </div>
          </div>

          <Panel delay={0.09}>
            <PanelTitle
              title="Software environment"
              icon={<Server className="h-4 w-4" />}
              subtitle="Versions reported by the backend process. Blank values were not exposed."
            />
            <div className="grid gap-6 lg:grid-cols-2">
              <KeyValue
                items={[
                  ["Operating system", snapshot.software.os ?? "—"],
                  ["OS release", snapshot.software.os_release ?? "—"],
                  ["Machine", snapshot.software.machine ?? "—"],
                  ["Python", snapshot.software.python_version ?? "—"],
                  ["PyTorch", snapshot.software.torch_version ?? "—"],
                  ["CUDA build", snapshot.software.torch_cuda_build ?? "—"],
                  ["HIP build", snapshot.software.torch_hip_build ?? "—"],
                  ["Triton", snapshot.software.triton_version ?? "not installed"],
                  ["Driver", snapshot.software.driver_version ?? "—"],
                  ["CUDA devices", snapshot.software.cuda_device_count],
                  ["Deployment mode", snapshot.deployment.mode],
                  ["Execution host", snapshot.deployment.execution_host],
                ]}
              />
              <div>
                <div className="label mb-2">CPU</div>
                <KeyValue
                  items={[
                    ["Status", snapshot.cpu.status],
                    ["Name", snapshot.cpu.name ?? "—"],
                    ["Architecture", snapshot.cpu.architecture ?? "—"],
                    ["Physical cores", snapshot.cpu.physical_cores ?? "—"],
                    ["Logical cores", snapshot.cpu.logical_cores ?? "—"],
                    ["Total RAM", fmtBytes(snapshot.cpu.total_memory_bytes)],
                    ["Available RAM", fmtBytes(snapshot.cpu.available_memory_bytes)],
                    ["Precisions", snapshot.cpu.supported_precisions.join(", ") || "—"],
                  ]}
                />
                {snapshot.deployment.notes.length ? (
                  <div className="mt-3 space-y-1">
                    {snapshot.deployment.notes.map((note, index) => (
                      <p key={index} className="text-[11px] leading-relaxed text-slate-600">
                        {note}
                      </p>
                    ))}
                  </div>
                ) : null}
                <div className="mt-3 flex items-center gap-2 text-[11px] text-slate-600">
                  <HardDrive className="h-3.5 w-3.5" /> Snapshot {new Date(snapshot.timestamp).toLocaleString()}
                </div>
              </div>
            </div>
          </Panel>
        </>
      ) : null}
    </div>
  );
}
