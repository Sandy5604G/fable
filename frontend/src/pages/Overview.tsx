import { Link } from "react-router-dom";
import {
  Activity,
  ArrowUpRight,
  BarChart3,
  BrainCircuit,
  Cpu,
  Gauge,
  HardDrive,
  Microscope,
  ShieldCheck,
  Sparkles,
  Workflow,
  Zap,
} from "lucide-react";
import { api, fmtMs, fmtX } from "../api/client";
import type { Experiment, Health } from "../api/types";
import { useApi } from "../hooks/useApi";
import { useHardware } from "../hooks/useHardware";
import { Badge, EmptyState, KeyValue, LoadingError, Notice, Panel, PanelTitle, Spinner, Stat } from "../components/ui";
import ResearchStatus from "../components/ResearchStatus";

const QUICK_ACTIONS = [
  {
    to: "/compiler",
    icon: Workflow,
    title: "Capture a model",
    body: "Trace with PyTorch FX or paste source for AST analysis, then inspect the fusion plan.",
  },
  {
    to: "/lab",
    icon: Microscope,
    title: "Run a kernel",
    body: "Execute and verify a real Triton kernel on the selected device with measured timing.",
  },
  {
    to: "/autotune",
    icon: Sparkles,
    title: "Autotune tiles",
    body: "Search BLOCK_M/N/K, warps and stages with grid, random, Bayesian or evolutionary strategies.",
  },
  {
    to: "/benchmarks",
    icon: BarChart3,
    title: "Benchmark vs PyTorch",
    body: "Median / mean / P95 latency and correctness gates before any speedup is reported.",
  },
];

export default function Overview() {
  const health = useApi<Health>(() => api.get<Health>("/health"), []);
  const { snapshot, loading: hardwareLoading } = useHardware(20000);
  const metrics = useApi<Record<string, any>>(() => api.get("/metrics"), []);
  const history = useApi<{ history: Experiment[] }>(() => api.get("/optimization/history?limit=5"), []);
  const benchmarks = useApi<{ results: Experiment[] }>(() => api.get("/benchmark/results?limit=5"), []);

  const selectedHw =
    snapshot?.devices.find((device) => device.device_id === snapshot.selection.selected_device) ?? null;
  const tritonStatus = snapshot?.capabilities.backends.triton_cuda?.status ?? null;
  const latest = history.data?.history?.[0] ?? null;
  const recentBench = benchmarks.data?.results?.[0] ?? null;

  return (
    <div className="space-y-6">
      <div className="flex flex-col gap-4 lg:flex-row lg:items-end lg:justify-between">
        <div>
          <div className="flex items-center gap-2">
            <Badge tone={tritonStatus === "available" ? "good" : selectedHw ? "warn" : "neutral"}>
              <span className="h-1.5 w-1.5 rounded-full bg-current" />
              {snapshot
                ? tritonStatus === "available"
                  ? "Triton execution available"
                  : tritonStatus === "untested"
                    ? "Triton backend untested"
                    : "Reference execution only"
                : "probing backend"}
            </Badge>
            {snapshot ? <Badge tone="info">selected: {snapshot.selection.selected_device}</Badge> : null}
          </div>
          <h1 className="mt-3 text-[22px] font-semibold leading-7 tracking-[-0.012em] text-slate-100">
            Command Center
          </h1>
          <p className="mt-1 max-w-2xl text-[13px] leading-5 text-slate-500">
            A compiler and measurement harness for fused MLP kernels: FX/AST capture, a real fusion
            decision engine, Triton kernels, numerical verification and CUDA-event benchmarking. Every
            number shown here comes from a run on this machine.
          </p>
        </div>
        <div className="flex flex-wrap gap-2">
          <Link to="/compiler" className="btn-primary">
            <Workflow className="h-4 w-4" /> Analyze a model
          </Link>
          <Link to="/lab" className="btn-ghost">
            <Zap className="h-4 w-4" /> Open Kernel Lab
          </Link>
        </div>
      </div>

      {health.error ? <LoadingError error={health.error} /> : null}

      <div className="grid gap-3 sm:grid-cols-2 xl:grid-cols-4">
        <Stat
          label="Device"
          value={selectedHw?.name ?? (snapshot ? snapshot.selection.selected_device : "—")}
          hint={
            selectedHw
              ? `${selectedHw.device_id} · ${selectedHw.vendor ?? "vendor unknown"} · CC ${selectedHw.compute_capability ?? "—"}`
              : snapshot
                ? "no accelerator selected"
                : "probing backend"
          }
          tone={selectedHw ? "accent" : "warn"}
          variant="text"
        />
        <Stat
          label="Device memory"
          value={selectedHw?.free_memory_gib != null ? `${selectedHw.free_memory_gib.toFixed(2)} GiB free` : "—"}
          hint={
            selectedHw?.total_memory_gib != null
              ? `of ${selectedHw.total_memory_gib.toFixed(2)} GiB probed · host ${snapshot?.deployment.execution_host}`
              : "no device memory reported"
          }
          tone={
            selectedHw?.free_memory_gib != null &&
            selectedHw.total_memory_gib &&
            selectedHw.free_memory_gib / selectedHw.total_memory_gib < 0.15
              ? "warn"
              : "default"
          }
          variant="text"
        />
        <Stat
          label="Experiments stored"
          value={metrics.data?.experiments ?? "—"}
          hint={`${metrics.data?.autotune_cache_entries ?? 0} autotune cache entries`}
        />
        <Stat
          label={latest ? "Last optimization" : "Optimization history"}
          value={latest?.result?.speedup ? fmtX(latest.result.speedup) : "—"}
          hint={latest ? `${latest.kernel ?? "kernel"} · ${new Date(latest.created_at).toLocaleString()}` : "Run an optimization to populate"}
          tone={latest?.result?.speedup && latest.result.speedup >= 1 ? "good" : "default"}
        />
      </div>

      <div className="grid gap-5 xl:grid-cols-3">
        <Panel className="xl:col-span-2" delay={0.05}>
          <PanelTitle
            title="Quick actions"
            subtitle="Each page runs the real backend. Nothing is simulated in the browser."
            icon={<Zap className="h-4 w-4" />}
          />
          <div className="grid gap-3 sm:grid-cols-2">
            {QUICK_ACTIONS.map((action) => (
              <Link
                key={action.to}
                to={action.to}
                className="group rounded-xl border border-white/[0.06] bg-white/[0.02] p-4 transition hover:border-fable-400/30 hover:bg-fable-400/[0.04]"
              >
                <div className="flex items-center justify-between">
                  <action.icon className="h-4 w-4 text-fable-400" />
                  <ArrowUpRight className="h-3.5 w-3.5 text-slate-600 transition group-hover:text-fable-300" />
                </div>
                <div className="mt-2.5 text-sm font-medium text-slate-200">{action.title}</div>
                <p className="mt-1 text-xs leading-relaxed text-slate-500">{action.body}</p>
              </Link>
            ))}
          </div>
        </Panel>

        <Panel delay={0.1}>
          <PanelTitle
            title="Backend hardware"
            subtitle="Probed from the process that executes FABLE. Unknown values stay blank rather than being invented."
            icon={<Cpu className="h-4 w-4" />}
            right={<Link to="/hardware" className="text-xs text-fable-300 hover:text-fable-200">Diagnostics</Link>}
          />
          {hardwareLoading && !snapshot ? (
            <Spinner label="Reading backend environment" />
          ) : (
            <KeyValue
              items={[
                ["Execution host", snapshot?.deployment.execution_host ?? "—"],
                ["Deployment", snapshot?.deployment.mode ?? "—"],
                ["Selected device", snapshot?.selection.selected_device ?? "—"],
                ["GPU", selectedHw?.name ?? "—"],
                ["Vendor", selectedHw?.vendor ?? "—"],
                ["Architecture", selectedHw?.architecture ?? "—"],
                ["Compute capability", selectedHw?.compute_capability ?? "—"],
                ["Triton", snapshot?.software.triton_version ?? "not installed"],
                ["CPU", snapshot?.cpu.name ?? "—"],
                ["Logical cores", snapshot?.cpu.logical_cores ?? "—"],
              ]}
            />
          )}
          {snapshot?.issues?.length ? (
            <div className="mt-3 space-y-2">
              {snapshot.issues.slice(0, 3).map((issue) => (
                <Notice key={issue.code} tone={issue.severity === "error" ? "bad" : "warn"}>
                  {issue.message}
                </Notice>
              ))}
            </div>
          ) : null}
        </Panel>
      </div>

      <div className="grid gap-5 xl:grid-cols-2">
        <Panel delay={0.15}>
          <PanelTitle
            title="Recent optimizations"
            subtitle="Stored in the local SQLite experiment database."
            icon={<Activity className="h-4 w-4" />}
            right={<Link to="/history" className="text-xs text-fable-300 hover:text-fable-200">View all</Link>}
          />
          {history.loading ? (
            <Spinner label="Loading history" />
          ) : history.data?.history?.length ? (
            <div className="overflow-x-auto">
              <table className="w-full">
                <thead>
                  <tr>
                    <th className="table-head pb-2">Kernel</th>
                    <th className="table-head pb-2 text-right">Speedup</th>
                    <th className="table-head pb-2 text-right">Baseline</th>
                    <th className="table-head pb-2">When</th>
                  </tr>
                </thead>
                <tbody>
                  {history.data.history.map((entry) => (
                    <tr key={entry.id}>
                      <td className="table-cell font-mono text-xs">{entry.kernel ?? "—"}</td>
                      <td className="table-cell text-right font-mono">
                        {entry.result?.speedup ? (
                          <span className={entry.result.speedup >= 1 ? "text-emerald-300" : "text-amber-300"}>
                            {fmtX(entry.result.speedup)}
                          </span>
                        ) : (
                          "—"
                        )}
                      </td>
                      <td className="table-cell text-right font-mono text-xs">{fmtMs(entry.result?.baseline_median_ms)}</td>
                      <td className="table-cell text-xs text-slate-500">
                        {new Date(entry.created_at).toLocaleString()}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          ) : (
            <EmptyState
              title="No optimization runs yet"
              hint="Open Compiler Studio and optimize a template to record the first measured comparison."
              icon={<ShieldCheck className="h-6 w-6" />}
            />
          )}
        </Panel>

        <Panel delay={0.2}>
          <PanelTitle
            title="Last benchmark"
            subtitle="Correctness-gated before timing. Outliers are visible in the P95 column."
            icon={<Gauge className="h-4 w-4" />}
            right={<Link to="/benchmarks" className="text-xs text-fable-300 hover:text-fable-200">Benchmark</Link>}
          />
          {benchmarks.loading ? (
            <Spinner label="Loading benchmark results" />
          ) : recentBench ? (
            <div className="space-y-3">
              <div className="flex flex-wrap items-center gap-2">
                <Badge tone="info">{recentBench.kernel ?? "kernel"}</Badge>
                <Badge>{recentBench.workload?.dtype ?? "dtype"}</Badge>
                <Badge tone={recentBench.result?.speedup && recentBench.result.speedup >= 1 ? "good" : "warn"}>
                  {fmtX(recentBench.result?.speedup)}
                </Badge>
              </div>
              <KeyValue
                items={[
                  ["FABLE median", fmtMs(recentBench.result?.optimized_median_ms)],
                  ["PyTorch median", fmtMs(recentBench.result?.baseline_median_ms)],
                  ["Dims", JSON.stringify(recentBench.workload?.dims ?? {})],
                  ["Correctness", recentBench.correctness?.allclose ? "within tolerance" : "not verified"],
                ]}
              />
              <Notice tone="info" title="Measurement honesty">
                Speedups are only reported when the optimized output passes the numerical check. A value
                below 1.0× is a real measurement, not hidden.
              </Notice>
            </div>
          ) : (
            <EmptyState
              title="No benchmarks recorded"
              hint="Run a benchmark from Kernel Lab or Benchmark Center to populate this panel."
              icon={<HardDrive className="h-6 w-6" />}
            />
          )}
        </Panel>
      </div>

      <ResearchStatus />

      <Panel delay={0.25}>
        <PanelTitle
          title="What is actually implemented"
          subtitle="FABLE reports capability levels instead of implying features that do not exist."
          icon={<BrainCircuit className="h-4 w-4" />}
        />
        <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-4">
          {[
            { title: "Full-graph fusion", body: "Single Triton kernel for Linear→activation→Linear MLPs, with a measured alternative two-kernel block pipeline.", tone: "good" as const },
            { title: "Numerical verification", body: "Max/mean abs error, RMSE, cosine similarity, NaN/Inf checks and explicit tolerance policy.", tone: "good" as const },
            { title: "Arbitrary graph fusion", body: "Transformer-scale graphs are detected and partially executed in PyTorch; only implemented patterns run in Triton.", tone: "warn" as const },
            { title: "vLLM deployment", body: "Experimental adapter. It reports unavailability unless vLLM actually accepts the artifacts.", tone: "warn" as const },
          ].map((item) => (
            <div key={item.title} className="rounded-xl border border-white/[0.06] bg-white/[0.02] p-4">
              <Badge tone={item.tone}>{item.title}</Badge>
              <p className="mt-2 text-xs leading-relaxed text-slate-500">{item.body}</p>
            </div>
          ))}
        </div>
      </Panel>
    </div>
  );
}
