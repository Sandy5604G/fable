import { Cpu, Server, Settings2, ShieldCheck } from "lucide-react";
import { api } from "../api/client";
import { useApi } from "../hooks/useApi";
import { Badge, CodeBlock, KeyValue, LoadingError, Notice, Panel, PanelTitle, Spinner } from "../components/ui";

export default function Settings() {
  const config = useApi<Record<string, any>>(() => api.get("/system/config"), []);
  const hardware = useApi<Record<string, any>>(() => api.get("/system/hardware"), []);
  const environment = useApi<Record<string, any>>(() => api.get("/system/environment"), []);
  const capabilities = useApi<Record<string, any>>(() => api.get("/capabilities"), []);
  const resolved = useApi<Record<string, any>>(() => api.get("/device/resolve?requested=auto"), []);

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-2xl font-semibold tracking-tight text-slate-100">Settings</h1>
        <p className="mt-1 max-w-3xl text-sm leading-relaxed text-slate-500">
          FABLE is configured through environment variables and files in the project directory. This page
          is read-only: it shows the effective configuration the running server is actually using, not a
          mock settings form.
        </p>
      </div>

      <div className="grid gap-5 xl:grid-cols-2">
        <Panel>
          <PanelTitle title="Effective configuration" icon={<Settings2 className="h-4 w-4" />} subtitle="Values from fable.config.settings (environment overrides applied)." />
          {config.loading ? (
            <Spinner label="Loading configuration" />
          ) : config.data ? (
            <KeyValue
              items={Object.entries(config.data).map(([key, value]) => [
                key,
                typeof value === "object" ? JSON.stringify(value) : String(value),
              ])}
            />
          ) : null}
          <div className="mt-3"><LoadingError error={config.error} /></div>
        </Panel>

        <Panel delay={0.05}>
          <PanelTitle title="Resolved device" icon={<Cpu className="h-4 w-4" />} subtitle="How 'auto' resolved for this process." />
          {resolved.loading ? (
            <Spinner label="Resolving device" />
          ) : resolved.data ? (
            <div className="space-y-3">
              <div className="flex items-center gap-2">
                <Badge tone={resolved.data.available ? "good" : "warn"}>{resolved.data.device ?? "cpu"}</Badge>
                <Badge tone="info">{resolved.data.available ? "CUDA" : "CPU reference"}</Badge>
              </div>
              <CodeBlock code={JSON.stringify(resolved.data, null, 2)} maxHeight={280} />
            </div>
          ) : null}
          <div className="mt-3"><LoadingError error={resolved.error} /></div>
        </Panel>

        <Panel delay={0.1}>
          <PanelTitle title="Hardware report" icon={<Server className="h-4 w-4" />} subtitle="Platform, driver and compatibility checks." />
          {hardware.loading ? (
            <Spinner label="Collecting hardware report" />
          ) : hardware.data ? (
            <CodeBlock code={JSON.stringify(hardware.data, null, 2)} maxHeight={360} />
          ) : null}
          <div className="mt-3"><LoadingError error={hardware.error} /></div>
        </Panel>

        <Panel delay={0.15}>
          <PanelTitle title="Capabilities" icon={<ShieldCheck className="h-4 w-4" />} subtitle="Explicit implementation status. Planned features are never presented as available." />
          {capabilities.loading ? (
            <Spinner label="Reading capabilities" />
          ) : capabilities.data ? (
            <div className="space-y-3">
              <div className="grid gap-2">
                {Object.entries(capabilities.data.execution ?? {}).map(([key, value]) => (
                  <div key={key} className="flex items-center justify-between rounded-lg border border-white/[0.06] bg-white/[0.02] px-3 py-2">
                    <span className="font-mono text-[11px] text-slate-400">{key}</span>
                    <Badge tone={String(value).startsWith("available") ? "good" : String(value).includes("not_implemented") ? "warn" : "info"}>
                      {String(value)}
                    </Badge>
                  </div>
                ))}
              </div>
              <Notice tone="info">
                {capabilities.data.integrations?.vllm_note}
              </Notice>
            </div>
          ) : null}
          <div className="mt-3"><LoadingError error={capabilities.error} /></div>
        </Panel>
      </div>

      <Panel delay={0.2}>
        <PanelTitle title="Environment snapshot" subtitle="Captured with every persisted experiment for reproducibility." />
        {environment.loading ? (
          <Spinner label="Loading environment" />
        ) : environment.data ? (
          <CodeBlock code={JSON.stringify(environment.data, null, 2)} maxHeight={420} />
        ) : null}
        <div className="mt-3"><LoadingError error={environment.error} /></div>
      </Panel>

      <Notice tone="warn" title="Changing configuration">
        Restart the API server after editing environment variables. FABLE does not expose a write API for
        settings, so a remote client can never silently change benchmark bounds or device selection.
      </Notice>
    </div>
  );
}
