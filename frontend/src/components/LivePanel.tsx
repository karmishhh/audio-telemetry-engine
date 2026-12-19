import { useEffect, useRef, useState } from "react";
import { api } from "../lib/api";
import { ENHANCER_LABELS, fmt } from "../lib/audio";
import { LiveSession, type Monitor, type PlayoutStats, type PostSessionOptions } from "../lib/live";
import type {
  Capabilities,
  EnhancerName,
  JobResponse,
  ReadyMsg,
  ServerMsg,
  StageTiming,
  StreamSummary,
  TelemetryMsg,
} from "../lib/types";
import { LatencyBar, LiveChart, type LiveChartHandle, Meter } from "./Charts";
import { JobView } from "./JobView";
import { LiveSpectrogram, type LiveSpectrogramHandle } from "./Spectrogram";
import { Button, Card, Pill, Select, Stat } from "./ui";

type Phase = "idle" | "starting" | "live" | "stopping";

function median(xs: number[]): number {
  if (!xs.length) return NaN;
  const s = [...xs].sort((a, b) => a - b);
  return s[Math.floor(s.length / 2)];
}

export function LivePanel({
  caps,
  enhancer,
  setEnhancer,
  mix,
  vad,
  post,
  presets,
}: {
  caps: Capabilities | null;
  enhancer: EnhancerName;
  setEnhancer: (e: EnhancerName) => void;
  mix: number;
  vad: boolean;
  post: PostSessionOptions;
  presets: string[];
}) {
  const [status, setStatus] = useState<string | null>(null);
  const [phase, setPhase] = useState<Phase>("idle");
  const [source, setSource] = useState<"mic" | "file">("mic");
  const [demoFile, setDemoFile] = useState<File | null>(null);
  const [monitor, setMonitor] = useState<Monitor>("enhanced");
  const [error, setError] = useState<string | null>(null);
  const [ready, setReady] = useState<ReadyMsg | null>(null);
  const [tel, setTel] = useState<TelemetryMsg | null>(null);
  const [rtt, setRtt] = useState<number>(NaN);
  const [playout, setPlayout] = useState<PlayoutStats>({ bufferedMs: 0, underruns: 0, skips: 0 });
  const [events, setEvents] = useState<{ event: string; t_s: number }[]>([]);
  const [job, setJob] = useState<JobResponse<StreamSummary> | null>(null);
  const session = useRef<LiveSession | null>(null);
  const rtts = useRef<number[]>([]);
  const specIn = useRef<LiveSpectrogramHandle>(null);
  const specOut = useRef<LiveSpectrogramHandle>(null);
  const chart = useRef<LiveChartHandle>(null);

  const streamable = Object.entries(caps?.enhancers ?? {}).filter(([, c]) => c.available && c.streaming);

  const onMessage = (msg: ServerMsg) => {
    if (msg.type === "telemetry") {
      setTel(msg);
      if (msg.mel_in) specIn.current?.push(msg.mel_in);
      if (msg.mel_out) specOut.current?.push(msg.mel_out);
      chart.current?.push({
        t: msg.t_s,
        inDb: msg.input.rms_dbfs,
        outDb: msg.output.rms_dbfs,
        floorIn: msg.input.noise_floor_dbfs,
        vad: msg.vad?.max_prob ?? null,
      });
      setRtt(median(rtts.current));
    } else if (msg.type === "vad") {
      setEvents((ev) => [{ event: msg.event, t_s: msg.t_s }, ...ev].slice(0, 8));
    } else if (msg.type === "config_ack") {
      setReady(msg);
    } else if (msg.type === "error") {
      setError(msg.message);
    } else if (msg.type === "status") {
      setStatus(msg.message);
    }
  };

  const start = async () => {
    setError(null);
    setJob(null);
    setTel(null);
    setEvents([]);
    rtts.current = [];
    specIn.current?.clear();
    specOut.current?.clear();
    chart.current?.clear();
    if (source === "file" && !demoFile) {
      setError("choose an audio file to stream");
      return;
    }
    setPhase("starting");
    const s = new LiveSession({
      onMessage,
      onRtt: (ms) => {
        rtts.current.push(ms);
        if (rtts.current.length > 100) rtts.current.shift();
      },
      onPlayout: setPlayout,
      onEnded: () => void stop(),
    });
    session.current = s;
    try {
      const r = await s.start({
        source: source === "mic" ? { kind: "mic" } : { kind: "file", file: demoFile! },
        enhancer,
        enhancerMix: mix,
        vad,
        monitor,
        post,
      });
      startedMix.current = mix;
      setReady(r);
      setPhase("live");
    } catch (e) {
      setError((e as Error).message);
      setPhase("idle");
      session.current = null;
    }
  };

  const stop = async () => {
    const s = session.current;
    if (!s) return;
    session.current = null;
    setPhase("stopping");
    setStatus("flushing stream · scoring session");
    const summary = await s.stop();
    setPhase("idle");
    setStatus(null);
    if (summary?.job_id) {
      try {
        setJob((await api.job(summary.job_id)) as JobResponse<StreamSummary>);
      } catch (e) {
        setError((e as Error).message);
      }
    }
  };

  useEffect(() => () => void session.current?.stop(), []);
  useEffect(() => session.current?.setMonitor(monitor), [monitor]);
  // the sidebar's dry/wet control switches live, like the enhancer
  const startedMix = useRef(mix);
  useEffect(() => {
    if (phase === "live" && mix !== startedMix.current) {
      session.current?.setMix(mix);
      startedMix.current = mix;
    }
  }, [mix, phase]);

  const live = phase === "live";
  const serverBuf = tel?.latency.buffered_ms ?? 0;
  const alg = ready?.algorithmic_latency_ms ?? 0;
  const e2e = alg + serverBuf + (Number.isFinite(rtt) ? rtt : 0) + playout.bufferedMs;
  const stages: StageTiming[] = Object.entries(tel?.latency.stages_ms ?? {}).map(([stage, ms]) => ({
    stage,
    ms,
    setup_ms: 0,
    skipped: false,
  }));

  return (
    <div className="space-y-4">
      <Card
        title="Live stream"
        right={
          live && ready ? (
            <span className="flex items-center gap-2 font-mono text-xs text-zinc-400">
              <span className="h-2 w-2 animate-pulse rounded-full bg-rose-500" />
              {ready.session_id} · {ready.sample_rate} Hz · {ready.encoding}
            </span>
          ) : null
        }
      >
        <div className="flex flex-wrap items-end gap-3">
          <div className="w-44">
            <Select
              label="Source"
              value={source}
              disabled={phase !== "idle"}
              onChange={(v) => setSource(v as "mic" | "file")}
              options={[
                { value: "mic", label: "Microphone" },
                { value: "file", label: "File, played as live" },
              ]}
            />
          </div>
          {source === "file" && (
            <label className="block">
              <span className="mb-1 block text-xs text-zinc-500">File (decoded by the browser)</span>
              <input
                type="file"
                accept="audio/*,.wav,.mp3,.flac,.ogg,.webm"
                disabled={phase !== "idle"}
                onChange={(e) => setDemoFile(e.target.files?.[0] ?? null)}
                className="block w-64 text-xs text-zinc-400 file:mr-2 file:rounded-md file:border-0 file:bg-zinc-700 file:px-2 file:py-1.5 file:text-zinc-100"
              />
            </label>
          )}
          <div className="w-60">
            <Select
              label={live ? "Enhancer (switches live)" : "Enhancer"}
              value={enhancer}
              onChange={(v) => {
                setEnhancer(v as EnhancerName);
                if (live) session.current?.switchEnhancer(v as EnhancerName);
              }}
              options={[
                { value: "none", label: ENHANCER_LABELS.none },
                ...Object.entries(caps?.enhancers ?? {}).map(([k, c]) => ({
                  value: k,
                  label: `${ENHANCER_LABELS[k] ?? k}${c.streaming ? "" : " (offline only)"}`,
                  disabled: !c.available || !c.streaming,
                })),
              ]}
            />
          </div>
          <div className="w-40">
            <Select
              label="Monitor (headphones!)"
              value={monitor}
              onChange={(v) => setMonitor(v as Monitor)}
              options={[
                { value: "enhanced", label: "Enhanced" },
                { value: "raw", label: "Raw input" },
                { value: "off", label: "Off" },
              ]}
            />
          </div>
          {phase === "idle" ? (
            <Button variant="primary" onClick={start} disabled={!streamable.length && enhancer !== "none"}>
              ● Start
            </Button>
          ) : (
            <Button variant="danger" onClick={stop} disabled={phase !== "live"}>
              ■ {phase === "stopping" ? "Finalising…" : phase === "starting" ? "Connecting…" : "Stop"}
            </Button>
          )}
          {error && <span className="text-sm text-rose-400">✕ {error}</span>}
          {status && phase === "stopping" && (
            <span className="flex items-center gap-2 text-sm text-cyan-300">
              <span className="h-3 w-3 animate-spin rounded-full border-2 border-cyan-300 border-t-transparent" />
              {status}…
            </span>
          )}
        </div>
        <p className="mt-3 text-xs text-zinc-500">
          The browser's own echo cancellation, noise suppression and AGC are disabled, so the selected server-side
          enhancer is the only processing. Audio goes up as 20 ms PCM16 chunks through an AudioWorklet and comes back
          through a 30 ms jitter-buffered player.
        </p>
      </Card>

      <div className="grid grid-cols-2 gap-4 lg:grid-cols-6">
        <Card className="col-span-2">
          <Stat
            label="End-to-end latency (est.)"
            value={live || tel ? fmt.ms(e2e) : "—"}
            tone="accent"
            sub={`alg ${fmt.ms(alg)} + server buf ${fmt.ms(serverBuf)} + RTT ${fmt.ms(rtt)} + playout ${fmt.ms(playout.bufferedMs)}`}
          />
        </Card>
        <Card>
          <Stat label="RTT p50" value={fmt.ms(rtt)} sub="chunk → enhanced audio back" />
        </Card>
        <Card>
          <Stat
            label="Server RTF"
            value={tel ? `${tel.latency.rtf.toFixed(3)}×` : "—"}
            sub={tel ? `${(1 / Math.max(tel.latency.rtf, 1e-6)).toFixed(0)}× faster than real-time` : undefined}
          />
        </Card>
        <Card>
          <Stat
            label="SNR in → out"
            value={
              tel ? (
                <>
                  <span className="text-zinc-400">{tel.input.snr_db?.toFixed(0) ?? "—"}</span>
                  <span className="text-cyan-300"> → {tel.output.snr_db?.toFixed(0) ?? "—"}</span>
                </>
              ) : (
                "—"
              )
            }
            sub="blind, rolling 3 s (dB)"
          />
        </Card>
        <Card>
          <div className="flex items-center gap-3">
            <span
              className={`h-4 w-4 rounded-full transition ${tel?.vad?.in_speech ? "bg-violet-400 shadow-[0_0_14px_#a78bfa]" : "bg-zinc-700"}`}
            />
            <Stat
              label="Voice activity"
              value={tel?.vad ? (tel.vad.in_speech ? "SPEECH" : "silence") : "—"}
              sub={tel?.vad ? `p=${tel.vad.max_prob?.toFixed(2)} · ${fmt.pct(tel.vad.speech_ratio)} speech` : undefined}
            />
          </div>
        </Card>
      </div>

      <div className="grid gap-4 lg:grid-cols-3">
        <Card title="Live spectrogram (raw vs enhanced)" className="lg:col-span-2">
          <div className="space-y-2">
            <LiveSpectrogram ref={specIn} label="input" />
            <LiveSpectrogram ref={specOut} label={`enhanced · ${ready?.enhancer ?? enhancer}`} />
          </div>
        </Card>
        <Card title="Levels">
          <div className="space-y-3">
            <Meter label="input RMS" db={tel?.input.rms_dbfs ?? -Infinity} peakDb={tel?.input.peak_dbfs} color="#a1a1aa" />
            <Meter label="enhanced RMS" db={tel?.output.rms_dbfs ?? -Infinity} color="#22d3ee" />
            <Meter label="input noise floor" db={tel?.input.noise_floor_dbfs ?? -Infinity} color="#f472b6" />
            {tel && (tel.input.clipped_samples ?? 0) > 0 && <Pill tone="bad">⚠ {tel.input.clipped_samples} clipped samples</Pill>}
            <div className="pt-1">
              <div className="mb-1 text-[11px] uppercase tracking-wider text-zinc-500">VAD events</div>
              <ul className="space-y-0.5 font-mono text-xs">
                {events.map((e, i) => (
                  <li key={i} className={e.event === "speech_start" ? "text-violet-300" : "text-zinc-500"}>
                    {e.t_s.toFixed(2)}s {e.event === "speech_start" ? "▶ speech" : "■ silence"}
                  </li>
                ))}
                {!events.length && <li className="text-zinc-600">—</li>}
              </ul>
            </div>
          </div>
        </Card>
      </div>

      <div className="grid gap-4 lg:grid-cols-3">
        <Card title="Rolling levels · 20 s" className="lg:col-span-2">
          <LiveChart ref={chart} />
          <div className="mt-2 flex gap-4 text-[11px] text-zinc-500">
            <span><span className="text-zinc-300">━</span> input</span>
            <span><span className="text-cyan-300">━</span> enhanced</span>
            <span><span className="text-pink-400">┅</span> input noise floor</span>
            <span><span className="text-violet-300">▮</span> speech</span>
          </div>
        </Card>
        <Card title="Per-interval stage cost">
          {tel ? (
            <LatencyBar stages={stages} totalMs={tel.latency.processing_ms} rtf={tel.latency.rtf} />
          ) : (
            <p className="text-sm text-zinc-500">start a stream to see live stage timings</p>
          )}
          {(playout.underruns > 0 || playout.skips > 0) && (
            <p className="mt-2 text-xs text-amber-400">
              playout: {playout.underruns} underruns · {playout.skips} latency-cap skips
            </p>
          )}
        </Card>
      </div>

      {job && (
        <>
          <h3 className="pt-2 text-sm font-semibold text-zinc-300">Session report</h3>
          <JobView key={job.job_id} jobId={job.job_id} report={job.report} presets={presets} />
        </>
      )}
    </div>
  );
}
