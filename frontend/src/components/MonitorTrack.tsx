import { useEffect, useRef, useState } from "react";
import { useStreamCharts } from "../hooks/useStreamCharts";
import { PERIOD_MS, type Reading } from "../lib/inspection";
import { api } from "../lib/api";
import { enhancerOptions, fmt, MIX_OPTIONS } from "../lib/audio";
import { position, type Track } from "../lib/monitor";
import type { Capabilities } from "../lib/types";
import { LiveChart, Meter, StreamLatency } from "./Charts";
import { LiveSpectrogram } from "./Spectrogram";
import { Card, Pill, Segmented, Select, Stat } from "./ui";

interface Props {
  track: Track;
  color: string;
  caps: Capabilities | null;
  active: boolean;
  cursor?: number;
  readings?: Reading[];
}

export function MonitorTrack({ track, color, caps, active, cursor, readings }: Props) {
  const { specIn, specOut, chart, push } = useStreamCharts();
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
    const skipped = last?.t_s == null ? 0 : track.t_s - last.t_s - PERIOD_MS / 1000;
    if (skipped > 0.001) {
      // Scalar samples continued arriving while frozen. Restore them, leaving holes
      // for missed messages. We do not retain a second copy of the spectrogram.
      chart.current?.restore(
        (readings ?? []).slice(0, -1).map((r) => ({
          t: r.end / 1000,
          inDb: r.rms,
          outDb: r.out,
          floorIn: r.floor,
          vad: r.vad,
        })),
      );
      specIn.current?.skip(skipped);
      specOut.current?.skip(skipped);
    }
    if (last?.enhancer !== enhancer || last?.enhancer_mix !== mix) specOut.current?.clear();
    push(position(track), { input, output, vad, mel_in: track.mel, mel_out: track.mel_out });
    previous.current = track;
  }, [track, input, output, vad, enhancer, mix, push, readings, chart, specIn, specOut]);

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

  const age = cursor == null ? null : position(track) - cursor;
  const marker = (seconds: number) =>
    age != null &&
    age >= 0 &&
    age <= seconds && (
      <div
        className="pointer-events-none absolute inset-y-0 z-10 w-px bg-white/90 shadow-[0_0_3px_black]"
        style={{ right: (100 * age) / seconds + "%" }}
      />
    );
  const label =
    active && stale ? "No data · 2s+" : !input ? "Waiting" : !vad ? "VAD off" : vad.in_speech ? "Speech" : "Silence";
  return (
    <Card
      className="min-w-0"
      title={
        <span className="flex items-center gap-2 font-mono text-sm normal-case tracking-normal">
          <span className="h-2 w-2 shrink-0 rounded-full" style={{ background: color }} />
          <span className="break-all text-zinc-100" title={track.session_id}>
            {track.track}
          </span>
          <span className="whitespace-nowrap text-xs text-zinc-500">{track.sample_rate / 1000} kHz</span>
        </span>
      }
      right={
        <div className="flex flex-wrap justify-end gap-2">
          {cursor != null && (
            <span className="hidden whitespace-nowrap font-mono text-xs text-zinc-400 sm:inline">
              At freeze · {fmt.time(position(track))}
            </span>
          )}
          {track.recording && <Pill tone="bad">{track.at_limit ? "Recording limit" : "REC"}</Pill>}
          <Pill tone={stale ? "warn" : vad?.in_speech ? "good" : "default"}>{label}</Pill>
        </div>
      }
    >
      <div className="space-y-3">
        <div className="flex flex-wrap items-end gap-3">
          <div className="min-w-0 flex-[1_1_190px]">
            <Select
              label="Compare on this track"
              value={enhancer}
              disabled={!active || busy}
              onChange={(name) => void change(name, mix)}
              options={[
                { value: "none", label: "Raw input" },
                ...enhancerOptions(caps?.enhancers, true).filter((option) => !option.disabled),
              ]}
            />
          </div>
          <div className="flex-[1_1_126px]">
            <Segmented
              label="Enhanced mix"
              value={mix}
              disabled={!active || busy || enhancer === "none"}
              onChange={(v) => void change(enhancer, v)}
              options={MIX_OPTIONS}
            />
          </div>
        </div>
        {(error || track.error) && (
          <p role="alert" className="text-xs text-rose-300">
            {error || track.error}
          </p>
        )}
        <div className="relative space-y-1.5">
          {marker(8)}
          <LiveSpectrogram ref={specIn} height={100} label="Raw · 8 s" />
          {output && <LiveSpectrogram ref={specOut} height={100} label={enhancer + " · " + mix * 100 + "%"} />}
        </div>
        <div className="grid grid-cols-2 gap-x-5 gap-y-2">
          <Meter label="Input RMS" db={input?.rms_dbfs ?? -Infinity} peakDb={input?.peak_dbfs} color={color} />
          <Meter label="Noise floor" db={input?.noise_floor_dbfs ?? -Infinity} color="#f472b6" />
          {output && (
            <>
              <Meter label="Output RMS" db={output.rms_dbfs} color="#34d399" />
              <Meter label="Output noise" db={output.noise_floor_dbfs} color="#f472b6" />
            </>
          )}
        </div>
        <div className="grid grid-cols-2 gap-3 sm:grid-cols-4">
          <Stat
            label="SNR · dB"
            value={input?.snr_db?.toFixed(1) ?? "—"}
            sub={output && "Out " + fmt.db(output.snr_db)}
          />
          <Stat
            label="Clipped total"
            value={track.clipped_samples ?? "—"}
            tone={track.clipped_samples ? "warn" : "default"}
          />
          <Stat label="Speech" value={fmt.pct(vad?.speech_ratio)} sub={vad && "VAD " + fmt.pct(vad.max_prob)} />
          <Stat
            label="Processing"
            value={fmt.ms(latency?.processing_ms)}
            tone={latency && latency.rtf >= 1 ? "warn" : "default"}
            sub="per 200 ms"
          />
        </div>
        <div>
          <div className="mb-1.5 flex flex-wrap gap-x-3 text-[11px] text-zinc-400">
            <span>Levels · 20 s</span>
            {output && <span>━ Input</span>}
            <span className="text-cyan-300">━ {output ? "Output" : "Input"}</span>
            <span className="text-pink-400">┅ Noise</span>
            <span className="text-violet-300">▮ Voice</span>
          </div>
          <div className="relative">
            <LiveChart ref={chart} height={74} interval={PERIOD_MS / 1000} />
            {marker(20)}
          </div>
        </div>
        <details className="border-t border-zinc-800 pt-2 text-xs text-zinc-400">
          <summary className="cursor-pointer hover:text-cyan-200">Processing stages and speech events</summary>
          <div className="my-3 flex flex-wrap justify-between gap-2 font-mono">
            <span>Time {fmt.time(position(track))}</span>
            <span>Algorithm {fmt.ms(latency?.algorithmic_ms)}</span>
            <span>Buffer {fmt.ms(latency?.buffered_ms)}</span>
          </div>
          {latency && <StreamLatency latency={latency} />}
          <ol className="mt-3 space-y-1 font-mono">
            {track.events
              ?.slice(-8)
              .reverse()
              .map((e) => (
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
