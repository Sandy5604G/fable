import { FormEvent, useEffect, useRef, useState } from "react";
import { ChevronDown, CornerDownLeft, Terminal } from "lucide-react";
import { api } from "../api/client";
import type { ChatResponse } from "../api/types";
import { useAction } from "../hooks/useApi";
import { Badge, CodeBlock, LoadingError, Notice, Panel, PanelTitle, Spinner } from "../components/ui";

interface Message {
  role: "user" | "assistant";
  text: string;
  meta?: ChatResponse;
}

function renderEmphasis(text: string) {
  return text.split(/(\*\*[^*]+\*\*)/g).map((part, index) =>
    part.length > 4 && part.startsWith("**") && part.endsWith("**") ? (
      <strong key={index} className="font-semibold text-slate-100">
        {part.slice(2, -2)}
      </strong>
    ) : (
      <span key={index}>{part}</span>
    ),
  );
}

const STARTERS = [
  "What did FABLE deliver, and what profit did it make?",
  "Why is my fused MLP slower than PyTorch?",
  "What GPU is this and what are its limits?",
  "Show the latest benchmark",
  "What kernels are implemented?",
  "How do I export a standalone kernel?",
];

export default function Chat() {
  const [messages, setMessages] = useState<Message[]>([
    {
      role: "assistant",
      text:
        "FABLE terminal online. This assistant is deterministic and grounded in live device, cache and\n" +
        "experiment data — it does not invent numbers. Ask about hardware, fusion decisions, measured\n" +
        "benchmarks, autotuning, implemented kernels, or how to use the tool.",
    },
  ]);
  const [input, setInput] = useState("");
  const [openMeta, setOpenMeta] = useState<number | null>(null);
  const bottom = useRef<HTMLDivElement>(null);

  const chat = useAction(async (message: string) => {
    const response = await api.post<ChatResponse>("/chat", { message });
    setMessages((prev) => [...prev, { role: "assistant", text: response.reply, meta: response }]);
    return response;
  });

  useEffect(() => {
    bottom.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages, chat.loading]);

  const send = (text: string) => {
    const trimmed = text.trim();
    if (!trimmed || chat.loading) return;
    setMessages((prev) => [...prev, { role: "user", text: trimmed }]);
    setInput("");
    chat.run(trimmed).catch(() => undefined);
  };

  const onSubmit = (event: FormEvent) => {
    event.preventDefault();
    send(input);
  };

  const last = messages[messages.length - 1];

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-2xl font-semibold tracking-tight text-slate-100">Terminal Chatbot</h1>
        <p className="mt-1 max-w-3xl text-sm leading-relaxed text-slate-500">
          Intent-routed answers built from the running system: device properties, the autotune cache and
          the experiment database. The response labels the engine so you always know it is rule-based,
          not a hosted language model.
        </p>
      </div>

      <div className="grid gap-5 xl:grid-cols-[minmax(0,1fr)_300px]">
        <Panel className="flex h-[calc(100vh-16rem)] min-h-[520px] flex-col p-0">
          <div className="flex items-center justify-between border-b border-white/[0.06] px-5 py-3">
            <div className="flex items-center gap-2 text-sm text-slate-300">
              <Terminal className="h-4 w-4 text-fable-400" />
              fable@local:~$
            </div>
            <Badge tone="info">{last?.meta?.engine ?? "deterministic-rules"}</Badge>
          </div>

          <div className="flex-1 space-y-4 overflow-y-auto px-5 py-4">
            {messages.map((message, index) => (
              <div key={index} className={`flex ${message.role === "user" ? "justify-end" : "justify-start"}`}>
                <div className={`max-w-[92%] ${message.role === "user" ? "text-right" : ""}`}>
                  <div className="mb-1 text-[10px] uppercase tracking-[0.16em] text-slate-600">
                    {message.role === "user" ? "you" : "fable"}
                  </div>
                  <div
                    className={`whitespace-pre-wrap rounded-xl px-4 py-3 text-left font-mono text-[12px] leading-relaxed ${
                      message.role === "user"
                        ? "border border-fable-400/20 bg-fable-400/[0.08] text-slate-100"
                        : "border border-white/[0.06] bg-ink-900/70 text-slate-300"
                    }`}
                  >
                    {renderEmphasis(message.text)}
                  </div>
                  {message.meta?.results ? (
                    <div className="mt-2 overflow-hidden rounded-xl border border-white/[0.08] bg-ink-950/40">
                      <div className="flex items-center justify-between border-b border-white/[0.06] bg-white/[0.02] px-3 py-2">
                        <span className="text-[10px] uppercase tracking-[0.14em] text-slate-500">
                          recorded medians
                        </span>
                        <span className="text-[10px] text-slate-600">1.00x or above would be a gain</span>
                      </div>
                      <table className="w-full text-left font-mono text-[11px]">
                        <thead>
                          <tr className="text-[9px] uppercase tracking-[0.12em] text-slate-600">
                            {message.meta.results.columns.map((column) => (
                              <th key={column} className="px-3 py-2 font-medium">
                                {column}
                              </th>
                            ))}
                          </tr>
                        </thead>
                        <tbody>
                          {message.meta.results.rows.map((row, rowIndex) => (
                            <tr key={rowIndex} className="border-t border-white/[0.04] text-slate-300">
                              {row.map((cell, cellIndex) => {
                                const isRatio = cellIndex === row.length - 1;
                                const value = parseFloat(cell);
                                const tone = !isRatio
                                  ? ""
                                  : value >= 1
                                    ? "text-emerald-400"
                                    : "text-amber-400";
                                return (
                                  <td key={cellIndex} className={`px-3 py-1.5 ${isRatio ? `font-semibold ${tone}` : ""}`}>
                                    {cell}
                                  </td>
                                );
                              })}
                            </tr>
                          ))}
                        </tbody>
                      </table>
                      {message.meta.results.note ? (
                        <div className="border-t border-white/[0.06] px-3 py-2 text-[10px] leading-relaxed text-slate-600">
                          {message.meta.results.note}
                        </div>
                      ) : null}
                    </div>
                  ) : null}
                  {message.meta ? (
                    <div className="mt-1.5 flex flex-wrap items-center gap-2 text-[10px] text-slate-600">
                      <span>intent: {message.meta.intent}</span>
                      {message.meta.grounded_data ? (
                        <>
                          <button
                            className="inline-flex items-center gap-1 hover:text-slate-300"
                            onClick={() => setOpenMeta(openMeta === index ? null : index)}
                          >
                            grounded data <ChevronDown className={`h-3 w-3 transition ${openMeta === index ? "rotate-180" : ""}`} />
                          </button>
                          {openMeta === index ? (
                            <div className="w-full">
                              <CodeBlock code={JSON.stringify(message.meta.grounded_data, null, 2)} maxHeight={220} />
                            </div>
                          ) : null}
                        </>
                      ) : null}
                    </div>
                  ) : null}
                </div>
              </div>
            ))}
            {chat.loading ? <Spinner label="Querying live data" /> : null}
            {chat.error ? <LoadingError error={chat.error} /> : null}
            <div ref={bottom} />
          </div>

          <form onSubmit={onSubmit} className="border-t border-white/[0.06] p-4">
            <div className="flex items-center gap-2 rounded-xl border border-white/10 bg-ink-950/70 px-3 py-2 focus-within:border-fable-400/40">
              <span className="font-mono text-xs text-fable-400">&gt;</span>
              <input
                className="flex-1 bg-transparent font-mono text-[12px] text-slate-200 outline-none placeholder:text-slate-600"
                placeholder="Ask about this machine or a measured result…"
                value={input}
                autoFocus
                onChange={(event) => setInput(event.target.value)}
              />
              <button
                type="submit"
                className="flex items-center gap-1 rounded-md border border-white/10 px-2 py-1 text-[10px] text-slate-400 hover:border-fable-400/40 hover:text-fable-300"
                disabled={chat.loading || !input.trim()}
              >
                <CornerDownLeft className="h-3 w-3" /> send
              </button>
            </div>
          </form>
        </Panel>

        <div className="space-y-5">
          <Panel>
            <PanelTitle title="Suggestions" subtitle="Prompts that route to grounded answers." />
            <div className="space-y-2">
              {STARTERS.map((starter) => (
                <button
                  key={starter}
                  onClick={() => send(starter)}
                  disabled={chat.loading}
                  className="w-full rounded-lg border border-white/[0.06] bg-white/[0.02] px-3 py-2 text-left text-xs leading-relaxed text-slate-400 transition hover:border-fable-400/30 hover:text-slate-200"
                >
                  {starter}
                </button>
              ))}
            </div>
          </Panel>
          <Notice tone="info" title="What this is">
            A deterministic assistant: keyword routing plus live tool output. It is fast, private and
            offline, but it cannot reason about arbitrary code. The Qwen panel under Model Runtime is a
            separate, real language model integration.
          </Notice>
        </div>
      </div>
    </div>
  );
}
