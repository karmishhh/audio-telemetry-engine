import { useCallback, useEffect, useRef, useState } from "react";
import { api } from "../lib/api";
import { fmt, orderPresets, PRESET_LABELS } from "../lib/audio";
import {
  isPipelineReport,
  type PipelineReport,
  type QualityDelta,
  type QualityReport,
  type RoutingInfo,
  type StageTiming,
  type StreamSummary,
  type Visuals,
} from "../lib/types";
import { LatencyBar, MosGauge, Timeline } from "./Charts";
import { Spectrogram } from "./Spectrogram";
import { Button, Card, Pill, Select, Stat } from "./ui";
import { Waveform } from "./Waveform";

type Report = PipelineReport | StreamSummary;

interface Normalised {
  badge: string;
  detection?: string;
  notes: string[];
  pre?: QualityReport;
  post?: QualityReport | null;
  delta?: QualityDelta | null;
  enhancer: string;
  algorithmicMs?: number;
  stages: StageTiming[];
  totalMs: number;
  setupMs?: number;
  rtf: number | null;
  duration: number;
  speechRatio?: number;
  sourceRate: number;
  mix?: number;
  routing?: RoutingInfo | null;
}

function normalise(r: Report): Normalised {
  if (isPipelineReport(r)) {
    return {
      badge: r.codec.badge,
      detection: `${r.codec.detection_method} · confidence ${(r.codec.confidence * 100).toFixed(0)}%`,
      notes: [...r.codec.notes, ...(r.enhancement?.notes ?? []), ...(r.diarization?.notes ?? [])],
      pre: r.quality_pre,
      post: r.quality_post,
      delta: r.quality_delta,
      enhancer: r.enhancement?.backend ?? "none",
      mix: r.enhancement?.mix,
      algorithmicMs: r.enhancement?.algorithmic_latency_ms,
      stages: r.telemetry.stages,
      totalMs: r.telemetry.total_ms,
      setupMs: r.telemetry.setup_ms,
      rtf: r.telemetry.rtf,
      duration: r.telemetry.audio_duration_s,
      speechRatio: r.vad?.speech_ratio,
      sourceRate: r.codec.sample_rate,
      routing: r.enhancement?.routing,
    };
  }
  return {
    badge: `Live stream | ${r.sample_rate}Hz | ${r.encoding}`,
    detection: `session ${r.session_id}`,
    notes: [
      r.note,
      ...r.enhancer_switches.map(
        (s) =>
          `switched to ${s.enhancer}${s.enhancer_mix != null && s.enhancer_mix < 1 ? ` (mix ${s.enhancer_mix})` : ""} at ${s.t_s}s`,
      ),
    ].filter(
      Boolean,
    ) as string[],
    pre: r.quality_pre,
    post: r.quality_post,
    delta: r.quality_delta,
    enhancer: r.enhancer,
    mix: r.enhancer_mix,
    algorithmicMs: r.algorithmic_latency_ms,
    stages: [
      { stage: "stream (live, all stages)", ms: r.processing_ms, setup_ms: 0, skipped: false },
      ...(r.post_analysis_ms != null
        ? [{ stage: "post-session analysis", ms: r.post_analysis_ms, setup_ms: 0, skipped: false }]
        : []),
    ],
    totalMs: r.processing_ms + (r.post_analysis_ms ?? 0),
    rtf: r.rtf,
    duration: r.duration_s,
    speechRatio: r.vad?.speech_ratio,
    sourceRate: r.sample_rate,
  };
}

function MetricGrid({ n }: { n: Normalised }) {
  const { pre, post, delta } = n;
  if (!pre) return null;
  const narrow = pre.effective_bandwidth_hz < 4200;
  return (
    <div className="grid grid-cols-2 gap-4 sm:grid-cols-3 xl:grid-cols-6">
      <Card className="col-span-2 sm:col-span-3 xl:col-span-2">
        <div className="grid grid-cols-3 gap-1">
          <MosGauge label="OVRL" pre={pre.dnsmos?.ovrl} post={post?.dnsmos?.ovrl} />
          <MosGauge label="SIG" pre={pre.dnsmos?.sig} post={post?.dnsmos?.sig} />
          <MosGauge label="BAK" pre={pre.dnsmos?.bak} post={post?.dnsmos?.bak} />
        </div>
        <p className="mt-2 text-center text-[11px] text-zinc-500">
          DNSMOS P.835 (1–5) · <span className="text-zinc-400">dashed = input</span> ·{" "}
          <span className="text-cyan-400">solid = enhanced</span>
          {!pre.dnsmos && " · model not loaded"}
        </p>
      </Card>
      <Card>
        <Stat
          label="SNR (blind)"
          value={
            <>
              <span className="text-zinc-400">{pre.snr_db?.toFixed(1) ?? "—"}</span>
              {post && <span className="text-cyan-300"> → {post.snr_db?.toFixed(1) ?? "—"}</span>}
            </>
          }
          sub={
            delta?.snr_db != null
              ? `Δ ${fmt.signed(delta.snr_db, 1)} dB${post && (post.snr_db ?? 0) >= 79 ? " · capped (gated)" : ""}`
              : "dB"
          }
        />
      </Card>
      <Card>
        <Stat
          label="Noise floor"
          value={
            <>
              <span className="text-zinc-400">{pre.noise_floor_dbfs.toFixed(0)}</span>
              {post && <span className="text-cyan-300"> → {post.noise_floor_dbfs.toFixed(0)}</span>}
            </>
          }
          sub={delta?.noise_floor_db != null ? `Δ ${fmt.signed(delta.noise_floor_db, 1)} dB` : "dBFS"}
        />
      </Card>
      <Card>
        <Stat
          label="Clipping"
          value={pre.clipping.is_clipped ? "CLIPPED" : "clean"}
          tone={pre.clipping.is_clipped ? "bad" : "good"}
          sub={`${pre.clipping.clipped_runs} runs · ${fmt.pct(pre.clipping.clip_ratio)} · peak ${pre.peak_dbfs.toFixed(1)} dBFS`}
        />
      </Card>
      <Card>
        <Stat
          label="Active speech"
          value={fmt.pct(n.speechRatio ?? pre.silence.active_ratio)}
          tone="accent"
          sub={`longest gap ${pre.silence.longest_silence_s.toFixed(2)} s`}
        />
      </Card>
      <Card>
        <Stat
          label="Bandwidth"
          value={`${(pre.effective_bandwidth_hz / 1000).toFixed(1)} kHz`}
          tone={narrow ? "warn" : "default"}
          sub={narrow ? "narrowband (telephony)" : "wideband"}
        />
      </Card>
      <Card>
        <Stat
          label="RT60 (blind)"
          value={pre.reverb.rt60_s != null ? `${pre.reverb.rt60_s.toFixed(2)} s` : "—"}
          sub={`confidence ${pre.reverb.confidence}`}
        />
      </Card>
      <Card>
        <Stat
          label="Crest / DC"
          value={`${pre.crest_factor_db.toFixed(1)} dB`}
          sub={`DC ${pre.dc_offset.toExponential(1)}`}
        />
      </Card>
      <Card>
        <Stat
          label="Enhancer"
          value={n.routing ? `auto → ${n.enhancer}` : n.enhancer}
          tone="accent"
          sub={[
            n.mix != null && n.mix < 1 && n.enhancer !== "none" ? `${Math.round(n.mix * 100)}% wet` : null,
            n.algorithmicMs != null ? `alg. latency ${n.algorithmicMs} ms` : null,
          ]
            .filter(Boolean)
            .join(" · ") || undefined}
        />
      </Card>
    </div>
  );
}

function RouterCard({ routing }: { routing: RoutingInfo }) {
  const preds = Object.entries(routing.predicted_delta_wer_pp ?? {});
  const span = Math.max(1, ...preds.map(([, v]) => Math.abs(v)));
  return (
    <Card title="ASR-aware routing" right={<span className="font-mono text-xs text-zinc-500">{routing.router}</span>}>
      <div className="grid gap-4 lg:grid-cols-[1fr_320px]">
        <div>
          <div className="text-sm text-zinc-300">
            Chose{" "}
            <span className="rounded bg-cyan-400/15 px-1.5 py-0.5 font-mono text-cyan-300">{routing.chosen}</span>{" "}
            to minimise predicted Whisper word-error rate.
          </div>
          {routing.path && routing.path.length > 0 && (
            <div className="mt-3 flex flex-wrap items-center gap-1.5 font-mono text-xs">
              {routing.path.map((p, i) => (
                <span key={i} className="flex items-center gap-1.5">
                  {i > 0 && <span className="text-zinc-600">→</span>}
                  <span className="rounded border border-zinc-700 bg-zinc-800/70 px-2 py-0.5 text-zinc-300">{p}</span>
                </span>
              ))}
            </div>
          )}
          <p className="mt-3 text-xs text-zinc-500">
            Denoisers can raise DNSMOS while hurting ASR, so the router is trained on measured WER, not perceived
            quality. It only enhances when the predicted gain clears a safety margin.
          </p>
        </div>
        {preds.length > 0 && (
          <div className="space-y-1.5">
            <div className="text-[11px] uppercase tracking-wider text-zinc-500">predicted ΔWER vs raw (pp)</div>
            {preds.map(([e, v]) => (
              <div key={e} className="flex items-center gap-2 font-mono text-xs">
                <span className={`w-24 ${e === routing.chosen ? "text-cyan-300" : "text-zinc-400"}`}>{e}</span>
                <div className="relative h-3 flex-1 rounded bg-zinc-800">
                  <div className="absolute left-1/2 top-0 h-full w-px bg-zinc-600" />
                  <div
                    className={`absolute top-0 h-full rounded ${v < 0 ? "bg-emerald-500/80" : "bg-rose-500/70"}`}
                    style={v < 0 ? { right: "50%", width: `${(-v / span) * 50}%` } : { left: "50%", width: `${(v / span) * 50}%` }}
                  />
                </div>
                <span className={`w-12 text-right ${v < 0 ? "text-emerald-400" : "text-rose-400"}`}>
                  {v > 0 ? "+" : ""}
                  {v.toFixed(1)}
                </span>
              </div>
            ))}
          </div>
        )}
      </div>
    </Card>
  );
}

function ABPlayer({
  jobId,
  hasEnhanced,
  sourceRate,
  onTime,
  seekRef,
}: {
  jobId: string;
  hasEnhanced: boolean;
  sourceRate: number;
  onTime: (t: number) => void;
  seekRef: React.MutableRefObject<(t: number) => void>;
}) {
  const preset = sourceRate >= 32_000 ? "wav_48k_pcm24" : "wav_16k_pcm16";
  const a = useRef<HTMLAudioElement>(null);
  const b = useRef<HTMLAudioElement>(null);
  const [which, setWhich] = useState<"A" | "B">(hasEnhanced ? "B" : "A");
  const [playing, setPlaying] = useState(false);
  const cur = () => (which === "A" ? a.current : b.current);

  useEffect(() => {
    let raf = 0;
    const tick = () => {
      const el = cur();
      if (el) onTime(el.currentTime);
      raf = requestAnimationFrame(tick);
    };
    raf = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(raf);
  });

  const switchTo = useCallback(
    (w: "A" | "B") => {
      if (w === which || (w === "B" && !hasEnhanced)) return;
      const from = which === "A" ? a.current : b.current;
      const to = w === "A" ? a.current : b.current;
      if (!from || !to) return;
      to.currentTime = from.currentTime; // sample-accurate enough for A/B by ear
      if (!from.paused) {
        void to.play();
        from.pause();
      }
      setWhich(w);
    },
    [which, hasEnhanced],
  );

  seekRef.current = (t: number) => {
    for (const el of [a.current, b.current]) if (el) el.currentTime = t;
  };

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if ((e.target as HTMLElement).tagName === "INPUT") return;
      if (e.key === "a" || e.key === "A") switchTo("A");
      if (e.key === "b" || e.key === "B") switchTo("B");
      if (e.key === " ") {
        e.preventDefault();
        toggle();
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  });

  const toggle = () => {
    const el = cur();
    if (!el) return;
    if (el.paused) {
      void el.play();
      setPlaying(true);
    } else {
      el.pause();
      setPlaying(false);
    }
  };

  return (
    <div className="flex flex-wrap items-center gap-3">
      <audio ref={a} src={api.audioUrl(jobId, "original", preset)} preload="auto" onEnded={() => setPlaying(false)} />
      {hasEnhanced && (
        <audio ref={b} src={api.audioUrl(jobId, "enhanced", preset)} preload="auto" onEnded={() => setPlaying(false)} />
      )}
      <Button variant="primary" onClick={toggle} className="w-24">
        {playing ? "❚❚ Pause" : "▶ Play"}
      </Button>
      <div className="inline-flex overflow-hidden rounded-lg border border-zinc-700">
        {(["A", "B"] as const).map((w) => (
          <button
            key={w}
            disabled={w === "B" && !hasEnhanced}
            onClick={() => switchTo(w)}
            className={`px-3 py-1.5 font-mono text-sm transition disabled:opacity-30 ${
              which === w ? (w === "A" ? "bg-zinc-200 text-zinc-900" : "bg-cyan-400 text-zinc-950") : "bg-zinc-800 text-zinc-300 hover:bg-zinc-700"
            }`}
          >
            {w === "A" ? "A · raw" : "B · enhanced"}
          </button>
        ))}
      </div>
      <span className="text-xs text-zinc-500">
        keys: <kbd className="rounded bg-zinc-800 px-1">A</kbd> <kbd className="rounded bg-zinc-800 px-1">B</kbd>{" "}
        <kbd className="rounded bg-zinc-800 px-1">space</kbd> · switching keeps position
      </span>
    </div>
  );
}

export function JobView({ jobId, report, presets }: { jobId: string; report: Report; presets: string[] }) {
  const n = normalise(report);
  const [vis, setVis] = useState<Visuals | null>(null);
  const [visErr, setVisErr] = useState<string | null>(null);
  const [t, setT] = useState(0);
  const [preset, setPreset] = useState("wav_16k_pcm16");
  const seekRef = useRef<(t: number) => void>(() => {});
  const box = useRef<HTMLDivElement>(null);

  useEffect(() => {
    let live = true;
    setVis(null);
    const width = Math.min(2400, Math.round((box.current?.clientWidth ?? 1200) * (window.devicePixelRatio || 1)));
    const t = setTimeout(() => {
      // deferred one tick so React StrictMode's mount/unmount/mount doesn't fetch twice
      api.visuals(jobId, width).then(
        (v) => live && setVis(v),
        (e) => live && setVisErr(String(e.message ?? e)),
      );
    }, 0);
    return () => {
      live = false;
      clearTimeout(t);
    };
  }, [jobId]);

  const hasEnhanced = Boolean(vis?.waveform.enhanced) || n.enhancer !== "none";
  const duration = vis?.duration_s ?? n.duration;
  const seek = (s: number) => seekRef.current(Math.max(0, Math.min(duration, s)));

  const downloadReport = () => {
    const blob = new Blob([JSON.stringify(report, null, 2)], { type: "application/json" });
    const url = URL.createObjectURL(blob);
    Object.assign(document.createElement("a"), { href: url, download: `telemetry-${jobId}.json` }).click();
    URL.revokeObjectURL(url);
  };

  return (
    <div className="space-y-4" ref={box}>
      <div className="flex flex-wrap items-center gap-2">
        <Pill tone="accent">{n.badge}</Pill>
        {n.detection && <span className="text-xs text-zinc-500">{n.detection}</span>}
        {n.pre?.clipping.is_clipped && <Pill tone="bad">⚠ clipping detected</Pill>}
        {n.pre && n.pre.effective_bandwidth_hz < 4200 && <Pill tone="warn">narrowband source</Pill>}
        {n.notes.map((note) => (
          <span key={note} className="rounded bg-zinc-800/70 px-2 py-0.5 text-[11px] text-zinc-400">
            {note}
          </span>
        ))}
      </div>

      <MetricGrid n={n} />

      {n.routing && <RouterCard routing={n.routing} />}

      <Card title="Stage-by-stage latency" right={<span className="font-mono text-xs text-zinc-500">job {jobId}</span>}>
        <LatencyBar stages={n.stages} totalMs={n.totalMs} setupMs={n.setupMs} rtf={n.rtf} audioS={duration} />
      </Card>

      <Card
        title="Before vs. after"
        right={<span className="font-mono text-xs text-zinc-400">{fmt.time(t)} / {fmt.time(duration)}</span>}
      >
        <div className="mb-4">
          <ABPlayer jobId={jobId} hasEnhanced={hasEnhanced} sourceRate={n.sourceRate} onTime={setT} seekRef={seekRef} />
        </div>
        {visErr && <p className="text-sm text-rose-400">visuals unavailable: {visErr}</p>}
        {!vis && !visErr && <div className="h-64 animate-pulse rounded-md bg-zinc-800/40" />}
        {vis && (
          <div className="grid gap-3 lg:grid-cols-2">
            <div className="space-y-2">
              <Waveform peaks={vis.waveform.original} duration={duration} color="#a1a1aa" label="A · raw" playhead={t} vad={vis.vad} onSeek={seek} />
              <Spectrogram mel={vis.mel.original} label="raw · log-mel" playhead={t} duration={duration} onSeek={seek} />
            </div>
            {vis.waveform.enhanced ? (
              <div className="space-y-2">
                <Waveform peaks={vis.waveform.enhanced} duration={duration} color="#22d3ee" label={`B · ${n.enhancer}`} playhead={t} vad={vis.vad} onSeek={seek} />
                <Spectrogram mel={vis.mel.enhanced} label="enhanced · log-mel" playhead={t} duration={duration} onSeek={seek} />
              </div>
            ) : (
              <div className="grid place-items-center rounded-md border border-dashed border-zinc-800 text-sm text-zinc-500">
                enhancement bypassed
              </div>
            )}
          </div>
        )}
      </Card>

      {vis && (vis.diarization.length > 0 || vis.vad.length > 0) && (
        <Card
          title="Speaker diarization & voice activity"
          right={
            report.diarization ? (
              <span className="font-mono text-xs text-zinc-500">
                {report.diarization.backend} · {report.diarization.num_speakers} speaker(s)
                {!isPipelineReport(report) && " · post-session"}
              </span>
            ) : undefined
          }
        >
          <Timeline turns={vis.diarization} vad={vis.vad} speakers={vis.speakers} duration={duration} playhead={t} onSeek={seek} />
          {vis.speakers.length > 0 && (
            <div className="mt-4 grid gap-3 [grid-template-columns:repeat(auto-fill,minmax(220px,1fr))]">
              {vis.speakers.map((p) => (
                <div key={p.speaker} className="rounded-lg border border-zinc-800 bg-zinc-950/40 p-3">
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <span className="font-mono text-sm text-zinc-200">{p.speaker}</span>
                    <Pill tone={p.gender === "unknown" ? "default" : "accent"}>
                      {p.gender} · {(p.gender_confidence * 100).toFixed(0)}%
                    </Pill>
                  </div>
                  <dl className="mt-2 grid grid-cols-2 gap-x-3 gap-y-1 font-mono text-xs">
                    <dt className="text-zinc-500">speech</dt>
                    <dd className="text-right text-zinc-300">{p.speech_s.toFixed(1)} s</dd>
                    <dt className="text-zinc-500">F0 median</dt>
                    <dd className="text-right text-zinc-300">{p.f0_median_hz ? `${p.f0_median_hz.toFixed(0)} Hz` : "—"}</dd>
                    <dt className="text-zinc-500">rate</dt>
                    <dd className="text-right text-zinc-300">{p.speaking_rate_sps ? `${p.speaking_rate_sps.toFixed(1)} syl/s` : "—"}</dd>
                    <dt className="text-zinc-500">method</dt>
                    <dd className="text-right text-zinc-400">{p.gender_method}</dd>
                  </dl>
                </div>
              ))}
            </div>
          )}
        </Card>
      )}

      <Card title="Export">
        <div className="flex flex-wrap items-end gap-3">
          <div className="w-64">
            <Select
              label="Output format"
              value={preset}
              onChange={setPreset}
              options={orderPresets(presets).map((p) => ({ value: p, label: PRESET_LABELS[p] ?? p }))}
            />
          </div>
          {hasEnhanced && (
            <a href={api.audioUrl(jobId, "enhanced", preset)} download>
              <Button variant="primary">↓ Enhanced</Button>
            </a>
          )}
          <a href={api.audioUrl(jobId, "original", preset)} download>
            <Button>↓ Original (transcoded)</Button>
          </a>
          {vis && vis.vad.length > 0 && (
            <a href={api.audioUrl(jobId, "speech", preset)} download>
              <Button>↓ Speech only (VAD-trimmed)</Button>
            </a>
          )}
          <Button onClick={downloadReport}>↓ JSON telemetry report</Button>
        </div>
      </Card>
    </div>
  );
}
