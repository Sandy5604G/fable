import { useEffect, useRef, useState } from "react";
import { BrainCircuit, DownloadCloud, Send, ServerCog, Square, Trash2 } from "lucide-react";
import { api, streamSse } from "../api/client";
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

interface InferenceStatusResponse {
  engine: {
    state: string;
    model_id: string | null;
    dtype: string | null;
    device: string | null;
    parameters: number | null;
    loaded_at: string | null;
    last_error: string | null;
    configured_model: string;
    notes: string[];
  };
  dependencies: Record<string, string | null>;
  gpu: Record<string, any>;
  ready: boolean;
  honesty_note: string;
}

interface StreamStats {
  prompt_tokens?: number;
  generated_tokens?: number;
  ttft_s?: number | null;
  decode_s?: number;
  tokens_per_second?: number | null;
  total_s?: number;
  note?: string;
}

export default function Inference() {
  const status = useApi<InferenceStatusResponse>(() => api.get("/inference/status"), []);
  const vllm = useApi<Record<string, any>>(() => api.get("/inference/vllm/status"), []);
  const [modelId, setModelId] = useState("Qwen/Qwen2.5-0.5B-Instruct");
  const [dtype, setDtype] = useState("float16");
  const [job, setJob] = useState<Record<string, any> | null>(null);
  const [prompt, setPrompt] = useState("Explain in three sentences why fusing an MLP activation saves memory traffic.");
  const [maxTokens, setMaxTokens] = useState(128);
  const [temperature, setTemperature] = useState(0.7);
  const [output, setOutput] = useState("");
  const [stats, setStats] = useState<StreamStats | null>(null);
  const [streaming, setStreaming] = useState(false);
  const [streamError, setStreamError] = useState<unknown>(null);
  const abortRef = useRef<AbortController | null>(null);

  const load = useAction(async () => {
    const response = await api.post<{ job_id: string; status: string }>("/inference/load", {
      model_id: modelId,
      dtype,
      max_new_tokens: 128,
    });
    setJob({ id: response.job_id, status: response.status });
    return response;
  });

  useEffect(() => {
    if (!job?.id || !["queued", "running"].includes(job.status)) return;
    const timer = window.setInterval(async () => {
      try {
        const next = await api.get<Record<string, any>>(`/jobs/${job.id}`);
        setJob(next);
        if (["succeeded", "failed", "cancelled"].includes(next.status)) {
          status.reload();
        }
      } catch {
        /* ignore transient polling errors */
      }
    }, 1500);
    return () => window.clearInterval(timer);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [job?.id, job?.status]);

  const unload = useAction(async () => {
    const response = await api.post<Record<string, any>>("/inference/unload");
    status.reload();
    return response;
  });

  const deploy = useAction(async () => api.post<Record<string, any>>("/inference/vllm/deploy", { model: modelId }));

  const generate = async () => {
    setStreaming(true);
    setStreamError(null);
    setOutput("");
    setStats(null);
    const controller = new AbortController();
    abortRef.current = controller;
    try {
      await streamSse(
        "/inference/generate",
        { prompt, max_new_tokens: maxTokens, temperature, top_p: 0.9, stream: true },
        {
          signal: controller.signal,
          onEvent: (event) => {
            if (event.type === "token") {
              setOutput((prev) => prev + event.text);
            } else if (event.type === "done") {
              setOutput(event.text ?? "");
              setStats(event);
            } else if (event.type === "error") {
              setStreamError(new Error(event.error ?? "Generation failed"));
            }
          },
        },
      );
    } catch (err) {
      if (!(err instanceof DOMException && err.name === "AbortError")) setStreamError(err);
    } finally {
      setStreaming(false);
      abortRef.current = null;
    }
  };

  const engine = status.data?.engine;
  const ready = status.data?.ready;

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-2xl font-semibold tracking-tight text-slate-100">Model Runtime</h1>
        <p className="mt-1 max-w-3xl text-sm leading-relaxed text-slate-500">
          Qwen2.5-0.5B-Instruct via transformers, streamed token by token with measured prefill and decode
          timing. Loading requires transformers/accelerate and runs on the selected backend device; failures
          are reported unchanged instead of falling back silently.
        </p>
      </div>

      <div className="grid gap-5 xl:grid-cols-[minmax(0,1fr)_minmax(0,1.2fr)]">
        <div className="space-y-5">
          <Panel>
            <PanelTitle
              title="Engine"
              icon={<BrainCircuit className="h-4 w-4" />}
              right={<Badge tone={ready ? "good" : engine?.state === "error" ? "bad" : "warn"}>{engine?.state ?? "unknown"}</Badge>}
            />
            {status.loading ? (
              <Spinner label="Reading engine status" />
            ) : engine ? (
              <div className="space-y-3">
                <KeyValue
                  items={[
                    ["Model", engine.model_id ?? engine.configured_model],
                    ["Dtype", engine.dtype ?? "—"],
                    ["Device", engine.device ?? "—"],
                    ["Parameters", engine.parameters ? `${(engine.parameters / 1e9).toFixed(3)} B` : "—"],
                    ["Loaded at", engine.loaded_at ?? "—"],
                    ["transformers", status.data?.dependencies?.transformers ?? "not installed"],
                    ["accelerate", status.data?.dependencies?.accelerate ?? "not installed"],
                  ]}
                />
                {engine.last_error ? <Notice tone="bad" title="Last error">{engine.last_error}</Notice> : null}
                {engine.notes.map((note, index) => <Notice key={index} tone="info">{note}</Notice>)}
                <Notice tone="info">{status.data?.honesty_note}</Notice>
                <div className="grid gap-3 sm:grid-cols-2">
                  <NumberField label="Max new tokens (load)" value={128} onChange={() => undefined} disabled hint="Configured per generation below" />
                  <div className="flex items-end gap-2">
                    <button className="btn-primary flex-1" disabled={load.loading || ready} onClick={() => load.run().catch(() => undefined)}>
                      <DownloadCloud className="h-4 w-4" /> {ready ? "Loaded" : load.loading ? "Starting…" : "Load model"}
                    </button>
                    <button className="btn-ghost" disabled={!ready || unload.loading} onClick={() => unload.run().catch(() => undefined)}>
                      <Trash2 className="h-4 w-4" /> Unload
                    </button>
                  </div>
                </div>
                {job ? (
                  <div className="rounded-lg border border-white/[0.06] bg-white/[0.02] px-3 py-2 text-xs">
                    <div className="flex items-center justify-between">
                      <span className="text-slate-500">Load job {job.id}</span>
                      <Badge tone={job.status === "succeeded" ? "good" : job.status === "failed" ? "bad" : "warn"}>{job.status}</Badge>
                    </div>
                    {job.message ? <div className="mt-1 text-slate-500">{job.message}</div> : null}
                    {typeof job.progress === "number" ? (
                      <div className="mt-2 h-1.5 overflow-hidden rounded-full bg-white/10">
                        <div className="h-full rounded-full bg-fable-400 transition-all" style={{ width: `${Math.round(job.progress * 100)}%` }} />
                      </div>
                    ) : null}
                    {job.error ? <div className="mt-1 text-rose-300">{job.error}</div> : null}
                  </div>
                ) : null}
                <LoadingError error={load.error} />
                <LoadingError error={unload.error} />
              </div>
            ) : (
              <EmptyState title="Engine status unavailable" />
            )}
            <div className="mt-3"><LoadingError error={status.error} /></div>
          </Panel>

          <Panel>
            <PanelTitle title="vLLM adapter" icon={<ServerCog className="h-4 w-4" />} subtitle="Experimental. Reports success only if vLLM accepts the artifacts." />
            {vllm.data ? (
              <div className="space-y-3">
                <KeyValue
                  items={[
                    ["Adapter state", vllm.data.adapter_state ?? "—"],
                    ["vLLM installed", vllm.data.vllm?.installed ? "yes" : "no"],
                    ["Version", vllm.data.vllm?.version ?? "—"],
                    ["Probe", vllm.data.vllm?.note ?? vllm.data.vllm?.error ?? "—"],
                  ]}
                />
                <button className="btn-ghost w-full" disabled={deploy.loading} onClick={() => deploy.run().catch(() => undefined)}>
                  {deploy.loading ? "Validating artifacts…" : "Attempt deployment validation"}
                </button>
                {deploy.result ? (
                  <Notice tone={deploy.result.deployed ? "good" : "warn"} title={`Status: ${deploy.result.status}`}>
                    {deploy.result.reason ?? deploy.result.message ?? JSON.stringify(deploy.result)}
                  </Notice>
                ) : null}
                <Notice tone="info">{vllm.data.note}</Notice>
                <LoadingError error={deploy.error} />
              </div>
            ) : (
              <Spinner label="Probing vLLM" />
            )}
            <div className="mt-3"><LoadingError error={vllm.error} /></div>
          </Panel>
        </div>

        <Panel className="flex h-fit flex-col">
          <PanelTitle title="Generate" subtitle="Streaming events: start → token* → done with measured throughput." icon={<Send className="h-4 w-4" />} />
          <div className="space-y-3">
            <div>
              <div className="label mb-1.5">Prompt</div>
              <textarea className="field min-h-[110px] text-[13px]" value={prompt} onChange={(event) => setPrompt(event.target.value)} />
            </div>
            <div className="grid grid-cols-2 gap-3">
              <NumberField label="Max new tokens" value={maxTokens} onChange={setMaxTokens} min={1} max={512} />
              <NumberField label="Temperature" value={temperature} onChange={setTemperature} min={0} max={2} step={0.1} />
            </div>
            <div className="flex gap-2">
              <button className="btn-primary flex-1" disabled={!ready || streaming || !prompt.trim()} onClick={generate}>
                <Send className="h-4 w-4" /> {streaming ? "Streaming…" : "Generate"}
              </button>
              {streaming ? (
                <button className="btn-danger" onClick={() => abortRef.current?.abort()}>
                  <Square className="h-4 w-4" /> Stop
                </button>
              ) : null}
            </div>
            {!ready ? <Notice tone="warn">Load the model before generating. Loading downloads weights on first use.</Notice> : null}
          </div>

          <div className="mt-4 min-h-[220px] rounded-xl border border-white/[0.06] bg-ink-950/70 p-4">
            <div className="label mb-2">Output</div>
            {output ? (
              <div className="whitespace-pre-wrap font-mono text-[12px] leading-relaxed text-slate-300">{output}</div>
            ) : (
              <div className="text-xs text-slate-600">{streaming ? "Waiting for the first token…" : "No output yet."}</div>
            )}
          </div>

          {stats ? (
            <>
              <div className="mt-4 grid gap-3 sm:grid-cols-3">
                <Stat label="Time to first token" value={stats.ttft_s !== null && stats.ttft_s !== undefined ? `${(stats.ttft_s * 1000).toFixed(0)} ms` : "—"} />
                <Stat
                  label="Decode throughput"
                  value={stats.tokens_per_second ? `${stats.tokens_per_second.toFixed(1)} tok/s` : "—"}
                  tone="accent"
                  hint={stats.note}
                />
                <Stat label="Generated tokens" value={stats.generated_tokens ?? "—"} hint={`prompt: ${stats.prompt_tokens ?? "?"}`} />
              </div>
              <div className="mt-3">
                <Notice tone="info">
                  Throughput is computed over the decode window after the first streamed token; prefill and
                  tokenizer time are excluded, and this is labelled in the response.
                </Notice>
              </div>
            </>
          ) : null}
          <div className="mt-3"><LoadingError error={streamError} /></div>
        </Panel>
      </div>
    </div>
  );
}
