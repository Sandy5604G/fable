import { chart } from "../chartTheme";
import { useEffect, useRef, useState } from "react";
import { Area, AreaChart, CartesianGrid, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { Activity, Cpu, HardDrive, Thermometer } from "lucide-react";
import { api, fmtBytes } from "../api/client";
import type { MonitorResponse } from "../api/types";
import { useApi } from "../hooks/useApi";
import { Badge, EmptyState, KeyValue, LoadingError, Notice, Panel, PanelTitle, Spinner, Stat } from "../components/ui";

export default function Monitor() {
  const monitor = useApi<MonitorResponse>(() => api.get<MonitorResponse>("/system/monitor"), []);
  const [history, setHistory] = useState<Array<{ t: string; used: number; reserved: number; allocated: number }>>([]);
  const [paused, setPaused] = useState(false);
  const pausedRef = useRef(paused);
  pausedRef.current = paused;

  useEffect(() => {
    const timer = window.setInterval(async () => {
      if (pausedRef.current) return;
      try {
        const data = await api.get<MonitorResponse>("/system/monitor");
        monitor.setData(data);
        const memory = data.memory;
        if (memory) {
          setHistory((prev) => [
            ...prev.slice(-59),
            {
              t: new Date().toLocaleTimeString([], { minute: "2-digit", second: "2-digit" }),
              used: Number((memory.used_bytes / 2 ** 20).toFixed(1)),
              reserved: Number((memory.torch_reserved_bytes / 2 ** 20).toFixed(1)),
              allocated: Number((memory.torch_allocated_bytes / 2 ** 20).toFixed(1)),
            },
          ]);
        }
      } catch {
        /* keep the last sample; the error surface is shown from the initial load */
      }
    }, 2500);
    return () => window.clearInterval(timer);
  }, []);

  const data = monitor.data;
  const mem = data?.memory;
  const live = data?.live ?? {};
  const usedPct = mem ? (mem.used_bytes / mem.total_bytes) * 100 : null;
  const liveKeys = Object.keys(live).filter((key) => live[key] !== null && live[key] !== undefined && typeof live[key] !== "object");

  return (
    <div className="space-y-6">
      <div className="flex flex-col gap-3 sm:flex-row sm:items-end sm:justify-between">
        <div>
          <h1 className="text-2xl font-semibold tracking-tight text-slate-100">Runtime Monitor</h1>
          <p className="mt-1 max-w-3xl text-sm leading-relaxed text-slate-500">
            Live memory and driver fields for the selected backend device. Unknown values stay blank —
            no synthetic utilization numbers are generated.
          </p>
        </div>
        <div className="flex items-center gap-2">
          <button className="btn-ghost" onClick={() => setPaused((value) => !value)}>
            {paused ? "Resume polling" : "Pause polling"}
          </button>
          <Badge tone={monitor.error ? "bad" : "good"}>{monitor.error ? "disconnected" : paused ? "paused" : "live · 2.5 s"}</Badge>
        </div>
      </div>

      {monitor.loading && !data ? <Spinner label="Reading device state" /> : null}
      <LoadingError error={monitor.error} />

      <div className="grid gap-3 sm:grid-cols-2 xl:grid-cols-4">
        <Stat
          label="Device memory"
          value={mem ? `${(mem.used_bytes / 2 ** 30).toFixed(2)} / ${(mem.total_bytes / 2 ** 30).toFixed(1)} GiB` : "—"}
          hint={usedPct !== null ? `${usedPct.toFixed(1)}% used` : undefined}
          tone={usedPct !== null && usedPct > 85 ? "warn" : "default"}
        />
        <Stat label="Torch reserved" value={fmtBytes(mem?.torch_reserved_bytes)} hint="cache allocator" />
        <Stat label="Torch allocated" value={fmtBytes(mem?.torch_allocated_bytes)} hint="live tensors" />
        <Stat
          label="Triton metadata"
          value={data?.triton_compiled_kernels?.n_regs ? `${data.triton_compiled_kernels.n_regs} regs` : "not compiled"}
          hint={data?.triton_compiled_kernels?.name ?? "compile a kernel to populate"}
        />
      </div>

      <div className="grid gap-5 xl:grid-cols-[minmax(0,1.5fr)_minmax(0,1fr)]">
        <Panel delay={0.05}>
          <PanelTitle title="Memory timeline" icon={<Activity className="h-4 w-4" />} subtitle="Device-wide used memory and torch allocator counters (MiB)." />
          {history.length > 1 ? (
            <div className="h-72 w-full">
              <ResponsiveContainer width="100%" height="100%">
                <AreaChart data={history}>
                  <defs>
                    <linearGradient id="usedGradient" x1="0" y1="0" x2="0" y2="1">
                      <stop offset="0%" stopColor={chart.series[0]} stopOpacity={0.35} />
                      <stop offset="100%" stopColor={chart.series[0]} stopOpacity={0.02} />
                    </linearGradient>
                    <linearGradient id="reservedGradient" x1="0" y1="0" x2="0" y2="1">
                      <stop offset="0%" stopColor={chart.series[1]} stopOpacity={0.28} />
                      <stop offset="100%" stopColor={chart.series[1]} stopOpacity={0.02} />
                    </linearGradient>
                  </defs>
                  <CartesianGrid stroke={chart.grid} vertical={false} />
                  <XAxis dataKey="t" stroke={chart.axis} fontSize={11} tickLine={false} axisLine={false} />
                  <YAxis stroke={chart.axis} fontSize={11} tickLine={false} axisLine={false} unit=" MiB" width={60} />
                  <Tooltip
                    contentStyle={chart.tooltip}
                  />
                  <Area type="monotone" dataKey="used" name="Device used" stroke={chart.series[0]} fill="url(#usedGradient)" strokeWidth={2} />
                  <Area type="monotone" dataKey="reserved" name="Torch reserved" stroke={chart.series[1]} fill="url(#reservedGradient)" strokeWidth={1.5} />
                  <Area type="monotone" dataKey="allocated" name="Torch allocated" stroke={chart.series[2]} fill="transparent" strokeWidth={1.5} />
                </AreaChart>
              </ResponsiveContainer>
            </div>
          ) : (
            <EmptyState title="Collecting samples" hint="The timeline appears after a few polling cycles." icon={<Activity className="h-6 w-6" />} />
          )}
          {!mem ? (
            <Notice tone="warn" title="Device memory unavailable">
              torch.cuda.mem_get_info failed. The monitor keeps polling, but it will not invent values.
            </Notice>
          ) : null}
        </Panel>

        <div className="space-y-5">
          <Panel delay={0.1}>
            <PanelTitle title="Device" icon={<Cpu className="h-4 w-4" />} />
            <KeyValue
              items={[
                ["Name", data?.gpu?.name ?? "—"],
                ["Compute capability", data?.gpu?.compute_capability ?? "—"],
                ["SMs", data?.gpu?.multiprocessor_count ?? "—"],
                ["Shared mem opt-in", fmtBytes(data?.gpu?.shared_memory_per_block_optin)],
                ["Registers/SM", data?.gpu?.registers_per_multiprocessor ?? "—"],
                ["Total VRAM", fmtBytes(data?.gpu?.total_memory_bytes)],
              ]}
            />
          </Panel>

          <Panel delay={0.15}>
            <PanelTitle title="nvidia-smi fields" icon={<HardDrive className="h-4 w-4" />} subtitle="Present only when the driver exposes them." />
            {liveKeys.length ? (
              <div className="space-y-1.5">
                {liveKeys.map((key) => (
                  <div key={key} className="flex items-center justify-between border-b border-white/[0.04] pb-1.5 text-xs">
                    <span className="text-slate-500">{key}</span>
                    <span className="font-mono text-slate-300">{String(live[key])}</span>
                  </div>
                ))}
              </div>
            ) : (
              <EmptyState title="No live driver fields" hint="nvidia-smi is unavailable or returned no parseable fields." icon={<Thermometer className="h-6 w-6" />} />
            )}
          </Panel>
        </div>
      </div>
    </div>
  );
}
