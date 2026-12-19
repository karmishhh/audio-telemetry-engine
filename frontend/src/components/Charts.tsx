import { forwardRef, useEffect, useImperativeHandle, useRef } from "react";
import { ctx2d, useCanvas } from "../hooks/useCanvas";
import { fmt, speakerColor, stageColor } from "../lib/audio";
import type { SpeakerProfile, SpeakerTurn, SpeechSegment, StageTiming, TelemetryMsg } from "../lib/types";

// ------------------------------------------------------------------ diarization timeline

export function Timeline({
  turns,
  vad,
  speakers,
  duration,
  playhead,
  onSeek,
}: {
  turns: SpeakerTurn[];
  vad: SpeechSegment[];
  speakers: SpeakerProfile[];
  duration: number;
  playhead?: number;
  onSeek?: (t: number) => void;
}) {
  const labels = [...new Set(turns.map((t) => t.speaker))].sort();
  const pct = (t: number) => `${(t / Math.max(duration, 1e-6)) * 100}%`;
  const profile = (s: string) => speakers.find((p) => p.speaker === s);
  const rows = [
    ...labels.map((s) => ({ key: s, segs: turns.filter((t) => t.speaker === s), color: speakerColor(s, labels) })),
    { key: "VAD", segs: vad, color: "#a78bfa" },
  ];
  return (
    <div
      className="relative select-none"
      onClick={(e) => {
        if (!onSeek) return;
        const r = e.currentTarget.getBoundingClientRect();
        const x = e.clientX - r.left - 132;
        if (x >= 0) onSeek((x / (r.width - 132)) * duration);
      }}
    >
      {rows.map((row) => {
        const p = profile(row.key);
        return (
          <div key={row.key} className="flex h-8 items-center">
            <div className="flex w-[132px] shrink-0 items-center gap-2 pr-2">
              <span className="h-2.5 w-2.5 rounded-full" style={{ background: row.color }} />
              <span className="truncate font-mono text-xs text-zinc-300">
                {row.key.replace("SPEAKER_", "SPK ")}
              </span>
              {p && (
                <span
                  className="rounded bg-zinc-800 px-1 text-[10px] text-zinc-400"
                  title={`${p.gender_method}, confidence ${p.gender_confidence}`}
                >
                  {p.gender === "female" ? "♀" : p.gender === "male" ? "♂" : "?"}
                  {p.f0_median_hz ? ` ${Math.round(p.f0_median_hz)}Hz` : ""}
                </span>
              )}
            </div>
            <div className="relative h-5 flex-1 overflow-hidden rounded bg-zinc-800/50">
              {row.segs.map((s, i) => (
                <div
                  key={i}
                  className="absolute top-0 h-full rounded-sm opacity-85"
                  style={{ left: pct(s.start_s), width: pct(s.end_s - s.start_s), background: row.color }}
                  title={`${s.start_s.toFixed(2)}–${s.end_s.toFixed(2)} s`}
                />
              ))}
            </div>
          </div>
        );
      })}
      {playhead != null && (
        <div
          className="pointer-events-none absolute top-0 h-full w-px bg-zinc-100"
          style={{ left: `calc(132px + (100% - 132px) * ${playhead / Math.max(duration, 1e-6)})` }}
        />
      )}
      <div className="ml-[132px] mt-1 flex justify-between font-mono text-[10px] text-zinc-500">
        {[0, 0.25, 0.5, 0.75, 1].map((f) => (
          <span key={f}>{fmt.time(f * duration)}</span>
        ))}
      </div>
    </div>
  );
}

// ------------------------------------------------------------------ latency breakdown

export function StreamLatency({ latency }: { latency: TelemetryMsg["latency"] }) {
  const stages = Object.entries(latency.stages_ms).map(([stage, ms]) => ({ stage, ms, setup_ms: 0, skipped: false }));
  return <LatencyBar stages={stages} totalMs={latency.processing_ms} rtf={latency.rtf} />;
}

export function LatencyBar({
  stages,
  totalMs,
  setupMs,
  rtf,
  audioS,
}: {
  stages: StageTiming[];
  totalMs: number;
  setupMs?: number;
  rtf: number | null;
  audioS?: number;
}) {
  const active = stages.filter((s) => !s.skipped && s.ms > 0);
  const sum = active.reduce((a, s) => a + s.ms, 0) || 1;
  return (
    <div>
      <div className="flex h-7 w-full overflow-hidden rounded-md ring-1 ring-zinc-800">
        {active.map((s) => (
          <div
            key={s.stage}
            className="h-full transition-all"
            style={{ width: `${(s.ms / sum) * 100}%`, background: stageColor(s.stage) }}
            title={`${s.stage}: ${fmt.ms(s.ms)}`}
          />
        ))}
      </div>
      <div className="mt-3 flex flex-wrap gap-x-4 gap-y-1.5 font-mono text-xs">
        {stages.map((s) => (
          <span key={s.stage} className={`flex items-center gap-1.5 ${s.skipped ? "text-zinc-600" : "text-zinc-300"}`}>
            <span className="h-2 w-2 rounded-sm" style={{ background: s.skipped ? "#3f3f46" : stageColor(s.stage) }} />
            {s.stage.replace("diagnostics_", "diag ").replace("enhance_", "")}:{" "}
            <span className={s.skipped ? "" : "text-zinc-100"}>{s.skipped ? "off" : fmt.ms(s.ms)}</span>
          </span>
        ))}
      </div>
      <div className="mt-3 flex flex-wrap gap-x-5 gap-y-1 border-t border-zinc-800 pt-2.5 font-mono text-xs text-zinc-400">
        <span>
          total <span className="text-zinc-100">{fmt.ms(totalMs)}</span>
        </span>
        {audioS != null && (
          <span>
            audio <span className="text-zinc-100">{audioS.toFixed(2)} s</span>
          </span>
        )}
        <span>
          RTF <span className="text-cyan-300">{rtf == null ? "—" : `${rtf.toFixed(3)}×`}</span>
          {rtf ? <span className="text-zinc-500"> ({(1 / rtf).toFixed(0)}× real-time)</span> : null}
        </span>
        {setupMs != null && (
          <span title="One-off model loading paid by this request (≈0 once the server is warm)">
            setup <span className="text-zinc-100">{fmt.ms(setupMs)}</span>
          </span>
        )}
      </div>
    </div>
  );
}

// ------------------------------------------------------------------ DNSMOS gauge

export function MosGauge({ pre, post, label }: { pre?: number | null; post?: number | null; label: string }) {
  const W = 150;
  const R = 58;
  const cx = W / 2;
  const cy = 68;
  const angle = (v: number) => Math.PI * (1 - (Math.min(5, Math.max(1, v)) - 1) / 4);
  const pt = (v: number, r = R) => [cx + r * Math.cos(angle(v)), cy - r * Math.sin(angle(v))];
  const arc = (a: number, b: number) => {
    const [x1, y1] = pt(a);
    const [x2, y2] = pt(b);
    return `M ${x1} ${y1} A ${R} ${R} 0 0 1 ${x2} ${y2}`;
  };
  const needle = (v: number, color: string, dashed = false) => {
    const [x, y] = pt(v, R - 8);
    return <line x1={cx} y1={cy} x2={x} y2={y} stroke={color} strokeWidth={dashed ? 2 : 3}
                 strokeDasharray={dashed ? "3 3" : undefined} strokeLinecap="round" />; // prettier-ignore
  };
  return (
    <div className="flex flex-col items-center">
      <svg viewBox={`0 0 ${W} 84`} className="w-full max-w-[170px]">
        <path d={arc(1, 2.5)} stroke="#7f1d1d" strokeWidth={9} fill="none" />
        <path d={arc(2.5, 3.5)} stroke="#78350f" strokeWidth={9} fill="none" />
        <path d={arc(3.5, 5)} stroke="#064e3b" strokeWidth={9} fill="none" />
        {pre != null && needle(pre, "#a1a1aa", true)}
        {post != null && needle(post, "#22d3ee")}
        <circle cx={cx} cy={cy} r={4} fill="#e4e4e7" />
        {[1, 2, 3, 4, 5].map((v) => {
          const [x, y] = pt(v, R + 11);
          return (
            <text key={v} x={x} y={y + 3} textAnchor="middle" fontSize={8} fill="#71717a">
              {v}
            </text>
          );
        })}
      </svg>
      <div className="-mt-1 text-[11px] uppercase tracking-wider text-zinc-500">{label}</div>
      <div className="font-mono text-sm tabular-nums">
        <span className="text-zinc-400">{pre?.toFixed(2) ?? "—"}</span>
        {post != null && (
          <>
            <span className="mx-1 text-zinc-600">→</span>
            <span className="text-cyan-300">{post.toFixed(2)}</span>
          </>
        )}
      </div>
    </div>
  );
}

// ------------------------------------------------------------------ live rolling chart

type Point = { t: number; inDb: number; outDb: number; floorIn: number; vad: number | null };

export interface LiveChartHandle {
  push: (p: Point) => void;
  restore: (points: Point[]) => void;
  clear: () => void;
}

/** 20-second rolling level trace (input vs. enhanced) with VAD probability underlay. */
export const LiveChart = forwardRef<LiveChartHandle, { height?: number; seconds?: number; interval?: number; endAt?: number }>(
  function LiveChart({ height = 120, seconds = 20, interval = 0.25, endAt }, handle) {
    const { ref, size } = useCanvas(height);
    const pts = useRef<Point[]>([]);

    const draw = () => {
      const c = ctx2d(ref.current, size.dpr);
      if (!c || !size.w) return;
      const { w, h } = size;
      c.clearRect(0, 0, w, h);
      const data = pts.current;
      const tEnd = endAt ?? (data.length ? data[data.length - 1].t : seconds);
      const tStart = tEnd - seconds;
      const X = (t: number) => ((t - tStart) / seconds) * w;
      const Y = (db: number) => h - ((Math.max(-90, Math.min(0, db)) + 90) / 90) * (h - 6) - 3;
      c.strokeStyle = "rgba(255,255,255,0.05)";
      c.fillStyle = "rgba(161,161,170,0.6)";
      c.font = "9px ui-monospace, monospace";
      for (const db of [-20, -40, -60, -80]) {
        c.beginPath();
        c.moveTo(0, Y(db));
        c.lineTo(w, Y(db));
        c.stroke();
        c.fillText(`${db}`, 2, Y(db) - 2);
      }
      for (const p of data) {
        if (p.vad != null && p.vad > 0.5) {
          c.fillStyle = `rgba(167,139,250,${0.06 + 0.12 * p.vad})`;
          c.fillRect(X(p.t) - (w * interval) / seconds - 0.5, 0, (w * interval) / seconds + 1, h);
        }
      }
      const line = (key: "inDb" | "outDb" | "floorIn", color: string, width: number, dash?: number[]) => {
        c.strokeStyle = color;
        c.lineWidth = width;
        c.setLineDash(dash ?? []);
        c.beginPath();
        data.forEach((p, i) => {
          if (!i || p.t - data[i - 1].t > interval * 1.5) c.moveTo(X(p.t), Y(p[key]));
          else c.lineTo(X(p.t), Y(p[key]));
        });
        c.stroke();
      };
      line("floorIn", "rgba(244,114,182,0.7)", 1, [4, 3]);
      line("inDb", "#a1a1aa", 1.5);
      line("outDb", "#22d3ee", 2);
      c.setLineDash([]);
    };

    useImperativeHandle(handle, () => ({
      restore(points) {
        pts.current = points;
        draw();
      },
      push(p) {
        pts.current.push(p);
        const cut = p.t - seconds - 1;
        while (pts.current.length && pts.current[0].t < cut) pts.current.shift();
        draw();
      },
      clear() {
        pts.current = [];
        draw();
      },
    }));
    useEffect(draw, [size]);

    return <canvas ref={ref} style={{ width: "100%", height }} className="block rounded-md bg-zinc-950/60" />;
  },
);

// ------------------------------------------------------------------ level meter

export function Meter({ db, peakDb, label, color }: { db: number; peakDb?: number; label: string; color: string }) {
  const pct = (v: number) => `${Math.max(0, Math.min(100, ((v + 80) / 80) * 100))}%`;
  return (
    <div>
      <div className="mb-1 flex justify-between text-[11px] text-zinc-500">
        <span className="uppercase tracking-wider">{label}</span>
        <span className="font-mono text-zinc-300">{Number.isFinite(db) ? `${db.toFixed(1)} dBFS` : "—"}</span>
      </div>
      <div className="relative h-2.5 overflow-hidden rounded-full bg-zinc-800">
        <div className="h-full rounded-full transition-[width] duration-200" style={{ width: pct(db), background: color }} />
        {peakDb != null && <div className="absolute top-0 h-full w-0.5 bg-zinc-100" style={{ left: pct(peakDb) }} />}
      </div>
    </div>
  );
}
