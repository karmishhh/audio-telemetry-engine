import { useEffect, useState } from "react";
import { fmt, SPEAKER_COLORS } from "../lib/audio";
import { speechTimeline, type Track } from "../lib/monitor";
import type { Capabilities } from "../lib/types";
import { MonitorReports } from "./MonitorReports";
import { MonitorTrack } from "./MonitorTrack";
import { Button, Card, Pill } from "./ui";

const color = (index: number) => SPEAKER_COLORS[index % SPEAKER_COLORS.length];

function Conversation({ source, tracks }: { source: string; tracks: Track[] }) {
  const { start, end, rows, gap, overlap } = speechTimeline(tracks);
  const pct = (n: number) => (100 * n) / Math.max(0.001, end - start) + "%";
  return (
    <div className="rounded-xl border border-zinc-800 bg-zinc-900/60 px-4 py-3">
      <div className="mb-3 flex flex-wrap items-center justify-between gap-2 font-mono text-xs">
        <h2 className="break-all font-semibold text-zinc-200">{source}</h2>
        <div className="flex flex-wrap gap-x-5 gap-y-1 text-zinc-400">
          {tracks.length > 1 && tracks.every((t) => t.vad) && (
            <>
              <span title="Last silent interval between different tracks within this window">
                Last gap <b className="text-zinc-100">{gap == null ? "—" : fmt.ms(gap * 1000)}</b>
              </span>
              <span title="Time with two or more tracks speaking within this window">
                Overlap <b className={overlap > 0 ? "text-amber-300" : "text-zinc-100"}>{fmt.ms(overlap * 1000)}</b>
              </span>
            </>
          )}
          <span>
            Audio time <b className="text-zinc-100">{fmt.time(end)}</b>
          </span>
        </div>
      </div>
      {tracks.map((track, i) => (
        <div className="my-1 flex items-center gap-3" key={track.session_id}>
          <span className="w-24 shrink-0 truncate font-mono text-xs" style={{ color: color(i) }}>
            {track.track}
          </span>
          <div className="relative h-4 flex-1 overflow-hidden rounded bg-zinc-800/80">
            {rows[i].map((s) => (
              <div
                key={s.start}
                className="absolute h-full rounded-sm opacity-85"
                title={s.start.toFixed(3) + "–" + s.end.toFixed(3) + " s"}
                style={{ left: pct(s.start - start), width: pct(s.end - s.start), background: color(i) }}
              />
            ))}
            {!track.vad && (
              <span className="absolute left-2 text-[10px] text-zinc-400">{track.input ? "VAD off" : "Waiting"}</span>
            )}
          </div>
        </div>
      ))}
      <div className="ml-[108px] flex justify-between font-mono text-[10px] text-zinc-500">
        {[0, 0.25, 0.5, 0.75, 1].map((f) => (
          <span key={f}>{fmt.time(start + f * (end - start))}</span>
        ))}
      </div>
    </div>
  );
}

function PublishHelp() {
  return (
    <Card title="Waiting for external audio">
      <div className="space-y-3 text-sm text-zinc-400">
        <p>Publish one mono audio/L16 stream per track. Use the same source and audio clock for related tracks.</p>
        <pre className="overflow-x-auto rounded-lg bg-zinc-950 p-3 text-xs leading-loose text-cyan-200">
          {`ffmpeg -re -i input.wav -ac 1 -ar 16000 -f s16be - | \\\n  curl -X POST -T - -H 'Content-Type: audio/L16; rate=16000' \\\n  '${location.origin}/v1/ingest?source=demo&track=voice'`}
        </pre>
        <p>Comparison only affects the copy in Studio. The default endpoint never records audio.</p>
        <p>
          For a session report, the publisher can explicitly send to <code>/v1/ingest/record</code>. Everyone with
          server access can see and download those recordings. Use a trusted server.
        </p>
      </div>
    </Card>
  );
}

export function MonitorPanel({ caps, presets }: { caps: Capabilities | null; presets: string[] }) {
  const [tracks, setTracks] = useState<Track[]>([]);
  const [status, setStatus] = useState("Connecting…");
  const [frozen, setFrozen] = useState<Track[] | null>(null);
  useEffect(() => {
    const feed = new EventSource("/v1/monitor");
    feed.onmessage = (event) => {
      const next: Track[] = JSON.parse(event.data);
      setStatus("Connected");
      setTracks(next);
    };
    feed.onerror = () => {
      setStatus("Reconnecting…");
      setTracks([]);
    };
    return () => feed.close();
  }, []);

  const shown = frozen ?? tracks;
  const sources = [...new Set(shown.map((t) => t.source))];
  return (
    <div className="space-y-4">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div className="flex flex-wrap items-center gap-3">
          <Pill tone={status === "Connected" ? "good" : "warn"}>{status}</Pill>
          <span className="text-sm text-zinc-300">
            {tracks.length} active {tracks.length === 1 ? "track" : "tracks"}
          </span>
          {frozen && <Pill tone="warn">Display frozen</Pill>}
        </div>
        {shown.length > 0 && (
          <div className="flex flex-wrap items-center gap-3">
            <span className="text-xs text-zinc-400">Settings shared across viewers · Source audio unchanged</span>
            <Button onClick={() => setFrozen(frozen ? null : tracks)}>{frozen ? "Resume" : "Freeze view"}</Button>
          </div>
        )}
      </div>
      {sources.map((source) => {
        const group = shown.filter((t) => t.source === source);
        return (
          <div key={source} className="space-y-3">
            <Conversation source={source} tracks={group} />
            <div className={`grid gap-4 ${group.length > 1 ? "lg:grid-cols-2" : ""}`}>
              {group.map((t, i) => (
                <MonitorTrack key={t.session_id} color={color(i)} track={t} caps={caps} active={!frozen} />
              ))}
            </div>
          </div>
        );
      })}
      <MonitorReports
        presets={presets}
        publishing={tracks
          .filter((t) => t.recording)
          .map((t) => t.session_id)
          .join()}
      />
      {!shown.length && <PublishHelp />}
    </div>
  );
}
