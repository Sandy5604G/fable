import { BookOpen, Boxes, Compass, FlaskConical, ShieldAlert } from "lucide-react";
import { CodeBlock, Notice, Panel, PanelTitle } from "../components/ui";

const PIPELINE = [
  { key: "capture", title: "Capture", body: "torch.fx symbolic trace + ShapeProp for runnable modules; Python AST for pasted source, which is executed only when you explicitly enable Run." },
  { key: "ir", title: "FABLE IR", body: "Dataflow graph of ops with shapes, dtypes, parameters and unsupported-op markers." },
  { key: "patterns", title: "Patterns", body: "Dataflow-based detection of MLP, gated-MLP, activation-epilogue and single-op lowerings." },
  { key: "plan", title: "Decision engine", body: "Legality, shared-memory feasibility, traffic estimate and an explicit full / block / no-fusion decision." },
  { key: "codegen", title: "Triton + exec", body: "Real Triton kernels with constexpr specialization; a measured two-kernel block pipeline as an alternative." },
  { key: "verify", title: "Correctness gate", body: "Reference comparison before any timing: max/mean abs error, RMSE, cosine, NaN/Inf." },
  { key: "bench", title: "Benchmark", body: "Warm-up, per-rep CUDA events, median/mean/P95, optional memory counters and environment snapshot." },
  { key: "tune", title: "Autotune", body: "Pruned search space over tiles/warps/stages, four strategies plus an experimental GRPO loop, JSON cache." },
];

const KERNELS = [
  ["fused_mlp", "Linear → GELU/ReLU/SiLU/tanh-GELU → Linear, optional 3-projection gated MLP", "implemented"],
  ["matmul", "Tiled GEMM, fp32 accumulation, optional bias and activation epilogue", "implemented"],
  ["matmul_gelu", "GEMM with fused activation epilogue", "implemented"],
  ["activation", "GELU, tanh-GELU, ReLU, SiLU, sigmoid", "implemented"],
  ["gated_elementwise", "gate ⊙ act(up)", "implemented"],
  ["softmax", "Row-wise numerically-stable softmax", "implemented"],
  ["layernorm", "Row-wise mean/variance normalisation with affine", "implemented"],
  ["flash_attention", "Attention", "planned — not executed"],
];

const LIMITS = [
  "Full-graph execution is limited to MLP-shaped candidates. Graphs with attention or other unsupported ops are analysed and explicitly not executed as a whole.",
  "The single-kernel fused MLP recomputes the gate/up projection for every N-tile when BLOCK_N < N. On this GPU that can make it slower than cuBLAS; the measured result is shown rather than hidden.",
  "Memory-traffic numbers are analytical byte counts, not hardware DRAM counters.",
  "Roofline peaks are derived estimates; bandwidth is unknown on platforms that hide bus width or memory clock.",
  "The vLLM adapter is experimental and unverified; it reports unavailability instead of a fake deployment.",
  "Qwen generation requires transformers + accelerate and downloads weights on first load; CPU fallback is refused rather than reporting misleading GPU throughput.",
  "No arbitrary user code is executed by the API. Source analysis is static.",
];

export default function About() {
  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-2xl font-semibold tracking-tight text-slate-100">About & Limits</h1>
        <p className="mt-1 max-w-3xl text-sm leading-relaxed text-slate-500">
          FABLE (Fast Autonomous Block-Level Execution) is an implementation-first optimizer: it captures
          a model, decides what is legal to fuse, emits real Triton kernels, verifies them against PyTorch
          and reports measurements. This page documents the architecture and, just as importantly, what it
          does not do.
        </p>
      </div>

      <Panel>
        <PanelTitle title="Pipeline" icon={<Boxes className="h-4 w-4" />} subtitle="Every stage exists in the package; none is a UI mock." />
        <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-4">
          {PIPELINE.map((stage, index) => (
            <div key={stage.key} className="relative rounded-xl border border-white/[0.06] bg-white/[0.02] p-4">
              <div className="flex items-center justify-between">
                <span className="font-mono text-[10px] text-slate-600">{String(index + 1).padStart(2, "0")}</span>
                <span className="h-1.5 w-1.5 rounded-full bg-fable-400/70" />
              </div>
              <div className="mt-2 text-sm font-medium text-slate-200">{stage.title}</div>
              <p className="mt-1 text-[11px] leading-relaxed text-slate-500">{stage.body}</p>
            </div>
          ))}
        </div>
      </Panel>

      <div className="grid gap-5 xl:grid-cols-2">
        <Panel delay={0.05}>
          <PanelTitle title="Kernels" icon={<FlaskConical className="h-4 w-4" />} subtitle="Actual status of every lowering in the catalog." />
          <div className="overflow-x-auto">
            <table className="w-full">
              <thead>
                <tr>
                  <th className="table-head pb-2">Name</th>
                  <th className="table-head pb-2">Description</th>
                  <th className="table-head pb-2">Status</th>
                </tr>
              </thead>
              <tbody>
                {KERNELS.map(([name, description, status]) => (
                  <tr key={name}>
                    <td className="table-cell font-mono text-xs">{name}</td>
                    <td className="table-cell text-xs text-slate-400">{description}</td>
                    <td className="table-cell">
                      <span className={status.startsWith("implemented") ? "text-emerald-300" : "text-amber-300"}>
                        {status}
                      </span>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </Panel>

        <Panel delay={0.1}>
          <PanelTitle title="Limitations" icon={<ShieldAlert className="h-4 w-4" />} subtitle="Read before trusting any number." />
          <ul className="space-y-2">
            {LIMITS.map((limit) => (
              <li key={limit} className="flex gap-2 text-xs leading-relaxed text-slate-400">
                <span className="mt-1 h-1 w-1 shrink-0 rounded-full bg-amber-400/80" />
                {limit}
              </li>
            ))}
          </ul>
          <div className="mt-4">
            <Notice tone="info" title="Reproducibility">
              Every persisted result includes the environment snapshot. Re-running on a different driver,
              clock or power state can produce different medians; FABLE reports the run, not a promise.
            </Notice>
          </div>
        </Panel>
      </div>

      <div className="grid gap-5 xl:grid-cols-2">
        <Panel delay={0.15}>
          <PanelTitle title="Python SDK" icon={<Compass className="h-4 w-4" />} />
          <CodeBlock
            code={`import fable
from fable.capture.templates import build_template, example_input_for

model = build_template("gelu_mlp")
x = example_input_for("gelu_mlp", batch=512)

fused = fable.optimize(model, (x,), strategy="grid", warmup=10, reps=30)
print(fused.speedup, fused.verified, fused.result.execution_strategy)

fused.save_report("outputs/report.json")
fused.export_kernel("outputs/fused_mlp.py")
out = fused(x)  # runs the measured winning strategy`}
            maxHeight={320}
          />
        </Panel>

        <Panel delay={0.2}>
          <PanelTitle title="CLI" icon={<BookOpen className="h-4 w-4" />} />
          <CodeBlock
            code={`python -m fable info
python -m fable analyze --template gelu_mlp --batch 512
python -m fable analyze --source model.py
python -m fable optimize --template gelu_mlp --strategy bayes --trials 12
python -m fable benchmark --kernel fused_mlp --M 256 --K 1024 --H 2048 --N 1024
python -m fable verify --kernel softmax --M 512 --N 1024
python -m fable profile --kernel matmul_gelu
python -m fable chat "why is fusion slower at M=1?"
python -m fable serve --host 127.0.0.1 --port 8000`}
            maxHeight={320}
          />
        </Panel>
      </div>

      <Panel delay={0.25}>
        <PanelTitle title="HTTP API" subtitle="Validation, bounded shapes and background jobs. No arbitrary code execution." />
        <div className="grid gap-2 sm:grid-cols-2 lg:grid-cols-3">
          {[
            ["GET /api/health", "liveness + device flags"],
            ["GET /api/system/gpu", "device properties"],
            ["GET /api/system/monitor", "live memory + driver fields"],
            ["POST /api/analyze", "template / source / file path"],
            ["POST /api/optimize", "sync or background optimization"],
            ["GET /api/jobs/{id}", "background job status"],
            ["POST /api/execute", "run one kernel"],
            ["POST /api/verify", "numerical comparison"],
            ["POST /api/benchmark", "timed comparison + persist"],
            ["POST /api/autotune", "configuration search"],
            ["POST /api/profiler", "M/K/N sweep"],
            ["POST /api/memory", "analytical traffic"],
            ["GET /api/roofline", "roofline point"],
            ["POST /api/chat", "grounded deterministic answers"],
            ["POST /api/inference/load", "Qwen load job"],
            ["POST /api/inference/generate", "JSON or SSE stream"],
            ["GET /api/benchmark/results", "stored benchmarks"],
            ["GET /api/optimization/history", "stored optimizations"],
          ].map(([route, description]) => (
            <div key={route} className="rounded-lg border border-white/[0.06] bg-white/[0.02] px-3 py-2">
              <div className="font-mono text-[11px] text-fable-300">{route}</div>
              <div className="mt-0.5 text-[10px] text-slate-500">{description}</div>
            </div>
          ))}
        </div>
      </Panel>
    </div>
  );
}
