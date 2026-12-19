import { useEffect, useRef, useState } from "react";
import type { LevelStats, MelPayload, TelemetryMsg } from "../lib/types";
import { Meter } from "./Charts";
import { LiveSpectrogram, type LiveSpectrogramHandle } from "./Spectrogram";
import { Card, Pill, Stat } from "./ui";

interface Track {
  session_id: string;
  source: string;
  track: string;
  sample_rate: number;
  offset_ms: number;
  t_s?: number;
  input?: LevelStats;
  mel?: MelPayload;
  vad?: TelemetryMsg["vad"];
  clipped_samples?: number;
}

function TrackCard({ track }: { track: Track }) {
  const spectrogram = useRef<LiveSpectrogramHandle>(null);
  // Snapshots also arrive when a different track changes.
  const last = useRef<number | undefined>(undefined);
  useEffect(() => {
    if (track.mel && track.t_s !== last.current) {
      spectrogram.current?.push(track.mel);
      last.current = track.t_s;
    }
  }, [track]);

  return (
    <Card
      title={<span className="break-all font-mono normal-case">{track.source} / {track.track}</span>}
      right={
        <div className="flex shrink-0 items-center gap-3 text-xs text-zinc-400">
          <span>{track.sample_rate / 1000} kHz</span>
          <Pill tone={track.vad?.in_speech ? "good" : "default"}>
            {!track.input ? "waiting" : !track.vad ? "VAD off" : track.vad.in_speech ? "speech" : "silence"}
          </Pill>
        </div>
      }
    >
      <div className="grid items-center gap-5 xl:grid-cols-[minmax(0,2fr)_minmax(240px,1fr)]">
        <LiveSpectrogram ref={spectrogram} label="input · 8 s" />
        <div className="space-y-2">
          <Meter label="RMS" db={track.input?.rms_dbfs ?? -Infinity} peakDb={track.input?.peak_dbfs} color="#22d3ee" />
          <Meter label="Noise floor" db={track.input?.noise_floor_dbfs ?? -Infinity} color="#f472b6" />
          <div className="grid grid-cols-3 gap-2">
            <Stat label="Time" value={((track.t_s ?? 0) + track.offset_ms / 1000).toFixed(1) + "s"} />
            <Stat label="SNR (dB)" value={track.input?.snr_db?.toFixed(1) ?? "—"} />
            <Stat label="Clipped" value={track.clipped_samples ?? "—"} tone={track.clipped_samples ? "warn" : "default"} />
          </div>
        </div>
      </div>
    </Card>
  );
}

export function MonitorPanel() {
  const [tracks, setTracks] = useState<Track[]>([]);
  const [status, setStatus] = useState("Connecting…");

  useEffect(() => {
    const feed = new EventSource("/v1/monitor");
    feed.onmessage = (event) => {
      setStatus("Connected");
      setTracks(JSON.parse(event.data));
    };
    feed.onerror = () => {
      setStatus("Reconnecting…");
      setTracks([]);
    };
    return () => feed.close();
  }, []);

  return (
    <div className="space-y-4">
      <Card title="External audio" right={<Pill tone={status === "Connected" ? "good" : "warn"}>{status}</Pill>}>
        <p className="text-sm text-zinc-300">
          {tracks.length ? `${tracks.length} active ${tracks.length === 1 ? "track" : "tracks"}` : "Waiting for an audio stream"}
        </p>
        {!tracks.length && (
          <div className="mt-3 space-y-2 text-xs text-zinc-400">
            <p>Stream a file in real time from a terminal with FFmpeg and curl.</p>
            <pre className="overflow-x-auto rounded-md bg-zinc-950 p-3 text-cyan-200">
              {`ffmpeg -re -i input.wav -ac 1 -ar 16000 -f s16be - | \\\n  curl -X POST -T - -H 'Content-Type: audio/L16; rate=16000' \\\n  '${location.origin}/v1/ingest?source=demo&track=voice'`}
            </pre>
          </div>
        )}
      </Card>
      {tracks.map((track) => <TrackCard key={track.session_id} track={track} />)}
    </div>
  );
}
