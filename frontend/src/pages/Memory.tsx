import { chart } from "../chartTheme";
import { useMemo, useState } from "react";
import {
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ReferenceDot,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { Database, Gauge, Timer } from "lucide-react";
import { api, fmtBytes } from "../api/client";
import type { DType } from "../api/types";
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
  Stat,
} from "../components/ui";

interface MemoryResponse {
  graph_traffic: Record<string, any>;
  candidate_traffic: Record<string, any> | null;
  dims: Record<string, number> | null;
  theoretical: boolean;
  note: string;
}

interface RooflinePoint {
  label: string;
  flops: number;
  bytes_moved: number;
  arithmetic_intensity: number | null;
  bound: string;
  attainable_tflops: number | null;
  achieved_tflops: number | null;
  roofline_utilisation_pct: number | null;
  latency_ms: number | null;
  peak_tflops_used: number | null;
  peak_bandwidth_used_gbps: number | null;
}

export default function Memory() {
  const [template, setTemplate] = useState("gelu_mlp");
  const [batch, setBatch] = useState(512);
  const [dtype, setDtype] = useState<DType>("float32");
  const [gated, setGated] = useState(false);
  const [latency, setLatency] = useState<number | null>(null);

  const memory = useAction(async () => {
    const result = await api.post<MemoryResponse>("/memory", { template: { template, batch, dtype } });
    return result;
  });
  const peaks = useApi<{ compute: any; bandwidth: any }>(() => api.get(`/roofline/peaks?dtype=${dtype}`), [dtype]);

  const dims = memory.result?.dims ?? { M: batch, K: 1024, H: 2048, N: 1024 };
  const roofline = useApi<{ point: RooflinePoint; compute_peak: any; bandwidth_peak: any }>(
    () =>
      api.get(
        `/roofline?m=${dims.M ?? batch}&k=${dims.K ?? 1024}&n=${dims.N ?? 1024}&h=${dims.H ?? 2048}&dtype=${dtype}&gated=${gated}${
          latency ? `&latency_ms=${latency}` : ""
        }`,
      ),
    [dims.M, dims.K, dims.N, dims.H, dtype, gated, latency],
  );

  const point = roofline.data?.point;
  const peakT = roofline.data?.compute_peak?.value_tflops ?? null;
  const peakBw = roofline.data?.bandwidth_peak?.value_gbps ?? null;

  const roof = useMemo(() => {
    if (!peakT) return [];
    const rows: Array<{ intensity: number; compute: number; memory: number | null; roof: number }> = [];
    for (let exponent = -1; exponent <= 3.001; exponent += 0.1) {
      const intensity = Math.pow(10, exponent);
      const memory = peakBw ? (intensity * peakBw) / 1000 : null;
      const attainable = memory ? Math.min(peakT, memory) : peakT;
      rows.push({
        intensity: Number(intensity.toFixed(2)),
        compute: peakT,
        memory: memory ? Number(memory.toFixed(3)) : null,
        roof: Number(attainable.toFixed(3)),
      });
    }
    return rows;
  }, [peakT, peakBw]);

  const traffic = memory.result?.candidate_traffic ?? memory.result?.graph_traffic;

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-2xl font-semibold tracking-tight text-slate-100">Memory & Roofline</h1>
        <p className="mt-1 max-w-3xl text-sm leading-relaxed text-slate-500">
          Byte counts are analytical (tensor element counts × dtype width) and explicitly labelled
          theoretical. The roofline is derived from device properties; if the driver does not expose
          bus width or memory clock, the bandwidth roof is reported as unknown instead of guessed.
        </p>
      </div>

      <Panel>
        <PanelTitle title="Workload" icon={<Database className="h-4 w-4" />} subtitle="Traffic is computed from the captured graph's tensor shapes." />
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
                { value: "transformer_block", label: "Transformer block" },
              ]}
            />
          </div>
          <div className="w-32">
            <NumberField label="Batch (M)" value={batch} onChange={setBatch} min={1} max={4096} />
          </div>
          <div className="w-40">
            <SelectField
              label="Dtype"
              value={dtype}
              onChange={(value) => setDtype(value as DType)}
              options={[
                { value: "float32", label: "float32" },
                { value: "float16", label: "float16" },
                { value: "bfloat16", label: "bfloat16" },
              ]}
            />
          </div>
          <div className="w-40">
            <NumberField label="Latency override (ms, optional)" value={latency ?? 0} onChange={(v) => setLatency(v > 0 ? v : null)} min={0} step={0.01} />
          </div>
          <button className="btn-primary" disabled={memory.loading} onClick={() => memory.run().catch(() => undefined)}>
            <Timer className="h-4 w-4" />
            {memory.loading ? "Computing…" : "Analyze memory"}
          </button>
        </div>
        {memory.loading ? <div className="mt-3"><Spinner label="Capturing graph and summing tensor bytes" /></div> : null}
        <div className="mt-3"><LoadingError error={memory.error} /></div>
      </Panel>

      <div className="grid gap-5 xl:grid-cols-2">
        <Panel delay={0.05}>
          <PanelTitle title="Traffic analysis" icon={<Database className="h-4 w-4" />} subtitle={memory.result?.note} />
          {traffic ? (
            <div className="space-y-3">
              <div className="grid gap-3 sm:grid-cols-3">
                <Stat label="Unfused bytes" value={fmtBytes(traffic.unfused?.total_bytes)} />
                <Stat label="Fused bytes" value={fmtBytes(traffic.fused?.total_bytes)} tone="accent" />
                <Stat label="Eliminated" value={fmtBytes(traffic.eliminated_bytes)} tone="good" />
              </div>
              <KeyValue
                items={[
                  ["Hidden tensor", fmtBytes(traffic.hidden_tensor_bytes)],
                  ["Hidden per call", fmtBytes(traffic.hidden_tensor_bytes)],
                  ["Launches", `${traffic.unfused?.launch_count ?? "?"} → ${traffic.fused?.launch_count ?? "?"}`],
                  ["Source", memory.result?.theoretical ? "analytical / theoretical" : "measured"],
                ]}
              />
              {memory.result?.graph_traffic ? (
                <div>
                  <div className="label mb-1.5">Per-op traffic</div>
                  <div className="max-h-56 overflow-auto">
                    <table className="w-full">
                      <thead>
                        <tr>
                          <th className="table-head pb-2">Op</th>
                          <th className="table-head pb-2">Read</th>
                          <th className="table-head pb-2">Write</th>
                          <th className="table-head pb-2">Params</th>
                        </tr>
                      </thead>
                      <tbody>
                        {(memory.result.graph_traffic.ops ?? []).map((op: any, index: number) => (
                          <tr key={index}>
                            <td className="table-cell font-mono text-[11px]">{op.op_id ?? op.label}</td>
                            <td className="table-cell font-mono text-[11px]">{fmtBytes(op.read_bytes)}</td>
                            <td className="table-cell font-mono text-[11px]">{fmtBytes(op.write_bytes)}</td>
                            <td className="table-cell font-mono text-[11px]">{fmtBytes(op.parameter_bytes)}</td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                </div>
              ) : null}
            </div>
          ) : (
            <EmptyState title="No traffic analysis yet" hint="Run an analysis to count bytes from the captured graph." />
          )}
        </Panel>

        <Panel delay={0.1}>
          <PanelTitle
            title="Roofline"
            icon={<Gauge className="h-4 w-4" />}
            subtitle="Log-log plot of attainable TFLOP/s versus arithmetic intensity."
            right={<Badge tone={!point ? "neutral" : point.bound.includes("memory") ? "warn" : "info"}>{point?.bound ?? "unknown"}</Badge>}
          />
          {point && roof.length ? (
            <div className="space-y-3">
              <div className="grid gap-3 sm:grid-cols-3">
                <Stat label="Achieved" value={point.achieved_tflops ? `${point.achieved_tflops.toFixed(2)} TFLOP/s` : "—"} tone="accent" />
                <Stat label="Attainable" value={point.attainable_tflops ? `${point.attainable_tflops.toFixed(2)} TFLOP/s` : "unknown"} />
                <Stat label="Utilisation" value={point.roofline_utilisation_pct ? `${point.roofline_utilisation_pct.toFixed(1)}%` : "—"} tone="good" />
              </div>
              <div className="h-72 w-full">
                <ResponsiveContainer width="100%" height="100%">
                  <LineChart data={roof} margin={{ top: 8, right: 12, bottom: 8, left: 0 }}>
                    <CartesianGrid stroke={chart.grid} />
                    <XAxis
                      dataKey="intensity"
                      type="number"
                      scale="log"
                      domain={["auto", "auto"]}
                      stroke={chart.axis}
                      fontSize={11}
                      tickLine={false}
                      axisLine={false}
                      tickFormatter={(value) => `${value}`}
                      label={{ value: "Arithmetic intensity (FLOP/byte)", position: "insideBottom", offset: -4, fill: chart.axis, fontSize: 11 }}
                    />
                    <YAxis
                      scale="log"
                      domain={["auto", "auto"]}
                      stroke={chart.axis}
                      fontSize={11}
                      tickLine={false}
                      axisLine={false}
                      unit=" TF"
                      width={56}
                    />
                    <Tooltip
                      contentStyle={chart.tooltip}
                    />
                    <Legend wrapperStyle={{ fontSize: 11 }} />
                    <Line type="monotone" dataKey="roof" name="Attainable roof" stroke={chart.bound} strokeDasharray="4 4" dot={false} strokeWidth={1.5} />
                    <Line type="monotone" dataKey="compute" name="Compute roof" stroke={chart.series[1]} dot={false} strokeDasharray="4 4" strokeWidth={1.5} />
                    {point.arithmetic_intensity && point.achieved_tflops ? (
                      <ReferenceDot
                        x={point.arithmetic_intensity}
                        y={point.achieved_tflops}
                        r={6}
                        fill={chart.candidate}
                        stroke="#0C0B0A"
                        strokeWidth={2}
                        ifOverflow="extendDomain"
                      />
                    ) : null}
                  </LineChart>
                </ResponsiveContainer>
              </div>
              <Notice tone="info" title="Assumptions">
                Compute peak is derived from SM count × clock × 128 lanes × 2 FLOP. Tensor-core FP16/BF16
                is modelled at 2× FP32, an architecture-dependent estimate — not a measured peak. The
                green dot is placed from the optional latency override; without it, only the roof is shown.
              </Notice>
            </div>
          ) : (
            <EmptyState title="Roofline unavailable" hint="The device may not expose the properties needed to derive a peak." />
          )}
          <div className="mt-3"><LoadingError error={roofline.error} /></div>
          {peaks.data ? (
            <div className="mt-3">
              <KeyValue
                items={[
                  ["Compute source", peaks.data.compute?.source ?? "—"],
                  ["Bandwidth source", peaks.data.bandwidth?.source ?? "—"],
                  ["Peak bandwidth", peaks.data.bandwidth?.value_gbps ? `${peaks.data.bandwidth.value_gbps.toFixed(1)} GB/s` : "unknown"],
                  ["Peak compute", peaks.data.compute?.value_tflops ? `${peaks.data.compute.value_tflops.toFixed(2)} TFLOP/s` : "unknown"],
                ]}
              />
            </div>
          ) : null}
        </Panel>
      </div>
    </div>
  );
}
