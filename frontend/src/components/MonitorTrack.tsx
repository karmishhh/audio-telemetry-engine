import { useEffect, useRef, useState } from "react";
import { api } from "../lib/api";
import { ENHANCER_LABELS, fmt } from "../lib/audio";
import { position, type Track } from "../lib/monitor";
import type { Capabilities } from "../lib/types";
import { LatencyBar, LiveChart, Meter, type LiveChartHandle } from "./Charts";
import { LiveSpectrogram, type LiveSpectrogramHandle } from "./Spectrogram";
import { Card, Pill, Segmented, Select, Stat } from "./ui";

interface Props {
  track: Track;
  color: string;
  caps: Capabilities | null;
  active: boolean;
}

export function MonitorTrack({ track, color, caps, active }: Props) {
  const raw = useRef<LiveSpectrogramHandle>(null);
  const wet = useRef<LiveSpectrogramHandle>(null);
  const chart = useRef<LiveChartHandle>(null);
  const previous = useRef<Track | null>(null);
  const [error, setError] = useState("");
  const [stale, setStale] = useState(false);
  const [busy, setBusy] = useState(false);
  const { input, output, latency, vad, enhancer = "none", enhancer_mix: mix = 1 } = track;

  useEffect(() => {
    setStale(false);
    if (!active) return;
    const timer = setTimeout(() => setStale(true), 2000);
    return () => clearTimeout(timer);
  }, [active, track.t_s]);

  useEffect(() => {
    // The shared feed may repeat this track or skip intermediate windows.
    const last = previous.current;
    if (!input || track.t_s == null || track.t_s === last?.t_s) return;
    const gap = last?.t_s != null && track.t_s - last.t_s > 0.201;
    if (gap) {
      raw.current?.clear();
      chart.current?.clear();
    }
    if (gap || last?.enhancer !== enhancer || last?.enhancer_mix !== mix) wet.current?.clear();
    if (track.mel) raw.current?.push(track.mel);
    if (track.mel_out) wet.current?.push(track.mel_out);
    chart.current?.push({
      t: position(track), inDb: input.rms_dbfs, outDb: output?.rms_dbfs ?? input.rms_dbfs,
      floorIn: input.noise_floor_dbfs, vad: vad?.max_prob ?? null,
    });
    previous.current = track;
  }, [track, input, output, vad, enhancer, mix]);

  async function change(name: string, value: number) {
    setBusy(true);
    setError("");
    try {
      await api.compare(track.session_id, name, value);
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setBusy(false);
    }
  }

  const label = active && stale ? "No data · 2s+" : !input ? "Waiting" : !vad ? "VAD off" : vad.in_speech ? "Speech" : "Silence";
  const stages = Object.entries(latency?.stages_ms ?? {}).map(([stage, ms]) => ({ stage, ms, setup_ms: 0, skipped: false }));
  return (
    <Card
      className="min-w-0"
      title={<span className="flex items-center gap-2 font-mono text-sm normal-case tracking-normal">
        <span className="h-2 w-2 shrink-0 rounded-full" style={{ background: color }} />
        <span className="break-all text-zinc-100" title={track.session_id}>{track.track}</span>
        <span className="whitespace-nowrap text-xs text-zinc-500">{track.sample_rate / 1000} kHz</span>
      </span>}
      right={<div className="flex flex-wrap justify-end gap-2">
        {track.recording && <Pill tone="bad">{track.at_limit ? "Recording limit" : "REC"}</Pill>}
        <Pill tone={stale ? "warn" : vad?.in_speech ? "good" : "default"}>{label}</Pill>
      </div>}
    >
      <div className="space-y-3">
        <div className="flex flex-wrap items-end gap-3">
          <div className="min-w-0 flex-[1_1_190px]">
            <Select label="Compare on this track" value={enhancer} disabled={!active || busy}
              onChange={(name) => void change(name, mix)}
              options={[
                { value: "none", label: "Raw input" },
                ...Object.entries(caps?.enhancers ?? {}).filter(([, c]) => c.streaming && c.available)
                  .map(([name]) => ({ value: name, label: ENHANCER_LABELS[name] ?? name })),
              ]} />
          </div>
          <div className="flex-[1_1_126px]">
            <Segmented label="Enhanced mix" value={mix} disabled={!active || busy || enhancer === "none"}
              onChange={(v) => void change(enhancer, v)}
              options={[0.25, 0.5, 1].map((v) => ({ value: v, label: v * 100 + "%" }))} />
          </div>
        </div>
        {(error || track.error) && <p role="alert" className="text-xs text-rose-300">{error || track.error}</p>}
        <div className="space-y-1.5">
          <LiveSpectrogram ref={raw} height={100} label="Raw · 8 s" />
          {output && <LiveSpectrogram ref={wet} height={100} label={enhancer + " · " + mix * 100 + "%"} />}
        </div>
        <div className="grid grid-cols-2 gap-x-5 gap-y-2">
          <Meter label="Input RMS" db={input?.rms_dbfs ?? -Infinity} peakDb={input?.peak_dbfs} color={color} />
          <Meter label="Noise floor" db={input?.noise_floor_dbfs ?? -Infinity} color="#f472b6" />
          {output && <>
            <Meter label="Output RMS" db={output.rms_dbfs} color="#34d399" />
            <Meter label="Output noise" db={output.noise_floor_dbfs} color="#f472b6" />
          </>}
        </div>
        <div className="grid grid-cols-2 gap-3 sm:grid-cols-4">
          <Stat label="SNR · dB" value={input?.snr_db?.toFixed(1) ?? "—"} sub={output && "Out " + fmt.db(output.snr_db)} />
          <Stat label="Clipped" value={track.clipped_samples ?? "—"} tone={track.clipped_samples ? "warn" : "default"} />
          <Stat label="Speech" value={fmt.pct(vad?.speech_ratio)} sub={vad && "VAD " + fmt.pct(vad.max_prob)} />
          <Stat label="Processing" value={fmt.ms(latency?.processing_ms)} tone={latency && latency.rtf >= 1 ? "warn" : "default"} sub="per 200 ms" />
        </div>
        <div>
          <div className="mb-1.5 flex flex-wrap gap-x-3 text-[11px] text-zinc-400">
            <span>Levels · 20 s</span>
            {output && <span>━ Input</span>}
            <span className="text-cyan-300">━ {output ? "Output" : "Input"}</span>
            <span className="text-pink-400">┅ Noise</span>
            <span className="text-violet-300">▮ Voice</span>
          </div>
          <LiveChart ref={chart} height={74} />
        </div>
        <details className="border-t border-zinc-800 pt-2 text-xs text-zinc-400">
          <summary className="cursor-pointer hover:text-cyan-200">Processing stages and speech events</summary>
          <div className="my-3 flex flex-wrap justify-between gap-2 font-mono">
            <span>Time {fmt.time(position(track))}</span><span>Algorithm {fmt.ms(latency?.algorithmic_ms)}</span>
            <span>Buffer {fmt.ms(latency?.buffered_ms)}</span>
          </div>
          {latency && <LatencyBar stages={stages} totalMs={latency.processing_ms} rtf={latency.rtf} />}
          <ol className="mt-3 space-y-1 font-mono">
            {track.events?.slice(-8).reverse().map((e) => (
              <li key={e.event + e.t_s}>
                {(e.t_s + track.offset_ms / 1000).toFixed(3)} s
                <span className={e.event === "speech_start" ? "text-violet-300" : ""}>
                  {e.event === "speech_start" ? " · Speech start" : " · Speech end"}
                </span>
              </li>
            ))}
            {!track.events?.length && <li>No speech events</li>}
          </ol>
        </details>
      </div>
    </Card>
  );
}
