import React from "react";
import { motion } from "framer-motion";
import { AlertTriangle, CheckCircle2, Info, Loader2, XCircle } from "lucide-react";

export function Panel({
  children,
  className = "",
  delay = 0,
}: {
  children: React.ReactNode;
  className?: string;
  delay?: number;
}) {
  return (
    <motion.section
      initial={{ opacity: 0, y: 6 }}
      animate={{ opacity: 1, y: 0 }}
      transition={{ duration: 0.22, delay, ease: [0.16, 1, 0.3, 1] }}
      className={`glass p-5 ${className}`}
    >
      {children}
    </motion.section>
  );
}

export function PanelTitle({
  title,
  subtitle,
  icon,
  right,
}: {
  title: string;
  subtitle?: string;
  icon?: React.ReactNode;
  right?: React.ReactNode;
}) {
  return (
    <div className="mb-4 flex items-start justify-between gap-4">
      <div className="flex items-start gap-3">
        {icon ? <div className="mt-0.5 text-fable-400">{icon}</div> : null}
        <div>
          <h2 className="text-[13px] font-semibold leading-[18px] text-slate-100">{title}</h2>
          {subtitle ? <p className="mt-1 max-w-2xl text-xs leading-relaxed text-slate-500">{subtitle}</p> : null}
        </div>
      </div>
      {right}
    </div>
  );
}

export function Stat({
  label,
  value,
  hint,
  tone = "default",
  variant = "figure",
}: {
  label: string;
  value: React.ReactNode;
  hint?: React.ReactNode;
  tone?: "default" | "good" | "warn" | "bad" | "accent";
  /** "figure" for quantities, "text" for names and free-form values. */
  variant?: "figure" | "text";
}) {
  const toneClass = {
    default: "text-slate-100",
    good: "text-emerald-300",
    warn: "text-amber-300",
    bad: "text-rose-300",
    accent: "text-fable-300",
  }[tone];
  return (
    <div className="glass-soft px-4 py-3">
      <div className="label">{label}</div>
      {variant === "figure" ? (
        <div className={`mt-1 font-mono text-xl font-medium leading-[26px] tnum ${toneClass}`}>{value}</div>
      ) : (
        <div
          className={`mt-1 truncate text-[13px] font-medium leading-[18px] ${toneClass}`}
          title={typeof value === "string" ? value : undefined}
        >
          {value}
        </div>
      )}
      {hint ? <div className="mt-0.5 text-[11px] leading-snug text-slate-600">{hint}</div> : null}
    </div>
  );
}

export function Badge({
  children,
  tone = "neutral",
}: {
  children: React.ReactNode;
  tone?: "neutral" | "good" | "warn" | "bad" | "info" | "purple";
}) {
  const classes = {
    neutral: "border-white/10 bg-white/[0.04] text-slate-300",
    good: "border-emerald-400/25 bg-emerald-400/10 text-emerald-300",
    warn: "border-amber-400/25 bg-amber-400/10 text-amber-300",
    bad: "border-rose-400/25 bg-rose-400/10 text-rose-300",
    info: "border-fable-400/25 bg-fable-400/10 text-fable-300",
    purple: "border-plasma-400/25 bg-plasma-400/10 text-plasma-400",
  }[tone];
  return (
    <span className={`inline-flex items-center gap-1 rounded-full border px-2 py-0.5 text-[11px] font-medium ${classes}`}>
      {children}
    </span>
  );
}

export function Spinner({ label }: { label?: string }) {
  return (
    <span className="inline-flex items-center gap-2 text-xs text-slate-400">
      <Loader2 className="h-3.5 w-3.5 animate-spin text-fable-400" />
      {label}
    </span>
  );
}

export function Field({
  label,
  hint,
  children,
}: {
  label: string;
  hint?: string;
  children: React.ReactNode;
}) {
  return (
    <label className="block">
      <span className="label">{label}</span>
      <div className="mt-1.5">{children}</div>
      {hint ? <span className="mt-1 block text-[11px] leading-snug text-slate-600">{hint}</span> : null}
    </label>
  );
}

export function NumberField({
  label,
  value,
  onChange,
  min,
  max,
  step = 1,
  hint,
  disabled,
}: {
  label: string;
  value: number;
  onChange: (value: number) => void;
  min?: number;
  max?: number;
  step?: number;
  hint?: string;
  disabled?: boolean;
}) {
  return (
    <Field label={label} hint={hint}>
      <input
        className="field font-mono"
        type="number"
        value={Number.isFinite(value) ? value : ""}
        min={min}
        max={max}
        step={step}
        disabled={disabled}
        onChange={(event) => onChange(Number(event.target.value))}
      />
    </Field>
  );
}

export function SelectField<T extends string>({
  label,
  value,
  options,
  onChange,
  hint,
  disabled,
}: {
  label: string;
  value: T;
  options: Array<{ value: T; label: string }>;
  onChange: (value: T) => void;
  hint?: string;
  disabled?: boolean;
}) {
  return (
    <Field label={label} hint={hint}>
      <select className="field" value={value} disabled={disabled} onChange={(e) => onChange(e.target.value as T)}>
        {options.map((option) => (
          <option key={option.value} value={option.value}>
            {option.label}
          </option>
        ))}
      </select>
    </Field>
  );
}

export function Toggle({
  label,
  checked,
  onChange,
}: {
  label: string;
  checked: boolean;
  onChange: (checked: boolean) => void;
}) {
  return (
    <button
      type="button"
      onClick={() => onChange(!checked)}
      className="flex w-full items-center justify-between rounded-lg border border-white/10 bg-white/[0.03] px-3 py-2 text-sm text-slate-300 transition hover:border-white/20"
    >
      <span>{label}</span>
      <span
        className={`relative h-5 w-9 rounded-full transition ${checked ? "bg-fable-500/80" : "bg-white/10"}`}
      >
        <span
          className={`absolute top-0.5 h-4 w-4 rounded-full bg-white shadow transition-all ${
            checked ? "left-[18px]" : "left-0.5"
          }`}
        />
      </span>
    </button>
  );
}

export function CodeBlock({ code, maxHeight = 420 }: { code: string; maxHeight?: number }) {
  return (
    <pre className="code" style={{ maxHeight }}>
      {code}
    </pre>
  );
}

export function EmptyState({ title, hint, icon }: { title: string; hint?: string; icon?: React.ReactNode }) {
  return (
    <div className="flex flex-col items-center justify-center gap-2 rounded-xl border border-dashed border-white/10 bg-white/[0.015] px-6 py-12 text-center">
      <div className="text-slate-600">{icon ?? <Info className="h-6 w-6" />}</div>
      <p className="text-sm text-slate-400">{title}</p>
      {hint ? <p className="max-w-md text-xs leading-relaxed text-slate-600">{hint}</p> : null}
    </div>
  );
}

export function Notice({
  tone = "info",
  title,
  children,
}: {
  tone?: "info" | "warn" | "bad" | "good";
  title?: string;
  children: React.ReactNode;
}) {
  const config = {
    info: { box: "border-fable-400/20 bg-fable-400/[0.06] text-fable-100", icon: <Info className="h-4 w-4 text-fable-400" /> },
    warn: { box: "border-amber-400/20 bg-amber-400/[0.06] text-amber-100", icon: <AlertTriangle className="h-4 w-4 text-amber-400" /> },
    bad: { box: "border-rose-400/20 bg-rose-400/[0.06] text-rose-100", icon: <XCircle className="h-4 w-4 text-rose-400" /> },
    good: { box: "border-emerald-400/20 bg-emerald-400/[0.06] text-emerald-100", icon: <CheckCircle2 className="h-4 w-4 text-emerald-400" /> },
  }[tone];
  return (
    <div className={`rounded-xl border px-4 py-3 text-xs leading-relaxed ${config.box}`}>
      <div className="flex gap-2.5">
        <div className="mt-0.5 shrink-0">{config.icon}</div>
        <div>
          {title ? <div className="mb-0.5 font-semibold">{title}</div> : null}
          <div className="opacity-90">{children}</div>
        </div>
      </div>
    </div>
  );
}

export function LoadingError({ error }: { error: unknown }) {
  if (!error) return null;
  const message = error instanceof Error ? error.message : String(error);
  return <Notice tone="bad" title="Request failed">{message}</Notice>;
}

export function KeyValue({ items }: { items: Array<[string, React.ReactNode]> }) {
  return (
    <dl className="grid gap-x-6 gap-y-2 text-sm sm:grid-cols-2">
      {items.map(([key, value]) => (
        <div key={key} className="flex items-baseline justify-between gap-3 border-b border-white/[0.04] pb-1.5">
          <dt className="text-xs text-slate-500">{key}</dt>
          <dd className="text-right font-mono text-xs tnum text-slate-300">{value}</dd>
        </div>
      ))}
    </dl>
  );
}
