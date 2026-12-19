import type { ReactNode } from "react";

export function Card({
  title,
  right,
  children,
  className = "",
}: {
  title?: ReactNode;
  right?: ReactNode;
  children: ReactNode;
  className?: string;
}) {
  return (
    <section
      className={`rounded-xl border border-zinc-800/80 bg-zinc-900/60 shadow-[0_0_0_1px_rgba(0,0,0,0.3)] ${className}`}
    >
      {(title || right) && (
        <header className="flex items-center justify-between gap-3 border-b border-zinc-800/80 px-4 py-2.5">
          <h2 className="text-[11px] font-semibold uppercase tracking-[0.14em] text-zinc-400">
            {title}
          </h2>
          {right}
        </header>
      )}
      <div className="p-4">{children}</div>
    </section>
  );
}

export function Stat({
  label,
  value,
  sub,
  tone = "default",
}: {
  label: string;
  value: ReactNode;
  sub?: ReactNode;
  tone?: "default" | "good" | "bad" | "warn" | "accent";
}) {
  const color = {
    default: "text-zinc-100",
    good: "text-emerald-400",
    bad: "text-rose-400",
    warn: "text-amber-400",
    accent: "text-cyan-300",
  }[tone];
  return (
    <div className="min-w-0">
      <div className="text-[11px] uppercase tracking-wider text-zinc-500">{label}</div>
      <div className={`mt-0.5 font-mono text-xl tabular-nums ${color}`}>{value}</div>
      {sub && <div className="mt-0.5 truncate text-xs text-zinc-500">{sub}</div>}
    </div>
  );
}

export function Toggle({
  label,
  checked,
  onChange,
  disabled,
  hint,
  note,
}: {
  label: string;
  checked: boolean;
  onChange: (v: boolean) => void;
  disabled?: boolean;
  hint?: string;
  note?: string;
}) {
  const on = checked && !disabled;
  return (
    <label
      className={`flex items-center justify-between gap-3 py-1.5 ${disabled ? "cursor-not-allowed opacity-50" : "cursor-pointer"}`}
      title={hint}
    >
      <span className="min-w-0">
        <span className="block text-sm text-zinc-300">{label}</span>
        {note && <span className="block text-[11px] leading-tight text-zinc-500">{note}</span>}
      </span>
      <button
        type="button"
        role="switch"
        aria-checked={on}
        disabled={disabled}
        onClick={() => onChange(!checked)}
        className={`relative h-5 w-9 shrink-0 rounded-full transition ${on ? "bg-cyan-500" : "bg-zinc-700"}`}
      >
        <span
          className={`absolute top-0.5 h-4 w-4 rounded-full shadow transition-all ${on ? "left-[18px] bg-white" : "left-0.5 bg-zinc-400"}`}
        />
      </button>
    </label>
  );
}

/** Small segmented control (a few mutually exclusive presets). */
export function Segmented<T extends string | number>({
  label,
  value,
  onChange,
  options,
  disabled,
  note,
}: {
  label: string;
  value: T;
  onChange: (v: T) => void;
  options: { value: T; label: string; title?: string }[];
  disabled?: boolean;
  note?: string;
}) {
  return (
    <div className={disabled ? "opacity-50" : undefined}>
      <span className="mb-1 block text-xs font-medium text-zinc-400">{label}</span>
      <div role="radiogroup" aria-label={label} className="flex rounded-lg bg-zinc-800/80 p-0.5">
        {options.map((o) => (
          <button
            key={String(o.value)}
            type="button"
            role="radio"
            aria-checked={o.value === value}
            disabled={disabled}
            title={o.title}
            onClick={() => onChange(o.value)}
            className={`flex-1 rounded-md px-2 py-1 text-xs transition ${
              o.value === value ? "bg-zinc-600 text-zinc-50 shadow" : "text-zinc-400 hover:text-zinc-200"
            } ${disabled ? "cursor-not-allowed" : ""}`}
          >
            {o.label}
          </button>
        ))}
      </div>
      {note && <p className="mt-1 text-[11px] leading-tight text-zinc-500">{note}</p>}
    </div>
  );
}

export function Select<T extends string>({
  label,
  value,
  onChange,
  options,
  disabled,
}: {
  label?: string;
  value: T;
  onChange: (v: T) => void;
  options: { value: T; label: string; disabled?: boolean; title?: string }[];
  disabled?: boolean;
}) {
  return (
    <label className="block">
      {label && <span className="mb-1 block text-xs text-zinc-500">{label}</span>}
      <select
        value={value}
        disabled={disabled}
        onChange={(e) => onChange(e.target.value as T)}
        className="w-full rounded-lg border border-zinc-700 bg-zinc-800/80 px-2.5 py-1.5 text-sm text-zinc-100 outline-none focus:border-cyan-500 disabled:opacity-50"
      >
        {options.map((o) => (
          <option key={o.value} value={o.value} disabled={o.disabled} title={o.title}>
            {o.label}
          </option>
        ))}
      </select>
    </label>
  );
}

export function Pill({ children, tone = "default" }: { children: ReactNode; tone?: string }) {
  const cls: Record<string, string> = {
    default: "border-zinc-700 bg-zinc-800 text-zinc-300",
    good: "border-emerald-700/60 bg-emerald-900/30 text-emerald-300",
    bad: "border-rose-700/60 bg-rose-900/30 text-rose-300",
    warn: "border-amber-700/60 bg-amber-900/30 text-amber-300",
    accent: "border-cyan-700/60 bg-cyan-900/30 text-cyan-200",
  };
  return (
    <span
      className={`inline-flex items-center gap-1.5 whitespace-nowrap rounded-full border px-2.5 py-0.5 font-mono text-xs ${cls[tone] ?? cls.default}`}
    >
      {children}
    </span>
  );
}

export function Button({
  children,
  onClick,
  variant = "default",
  disabled,
  className = "",
  type = "button",
}: {
  children: ReactNode;
  onClick?: () => void;
  variant?: "default" | "primary" | "danger" | "ghost";
  disabled?: boolean;
  className?: string;
  type?: "button" | "submit";
}) {
  const v = {
    default: "border-zinc-700 bg-zinc-800 hover:bg-zinc-700 text-zinc-100",
    primary: "border-cyan-500 bg-cyan-500 hover:bg-cyan-400 text-zinc-950 font-semibold",
    danger: "border-rose-500 bg-rose-500 hover:bg-rose-400 text-zinc-950 font-semibold",
    ghost: "border-transparent hover:bg-zinc-800 text-zinc-300",
  }[variant];
  return (
    <button
      type={type}
      onClick={onClick}
      disabled={disabled}
      className={`inline-flex items-center justify-center gap-2 rounded-lg border px-3 py-1.5 text-sm transition disabled:cursor-not-allowed disabled:opacity-40 ${v} ${className}`}
    >
      {children}
    </button>
  );
}
