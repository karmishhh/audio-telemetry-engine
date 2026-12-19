import { useEffect, useState } from "react";
import { SPEAKER_COLORS } from "../lib/audio";
import { advance, type Snapshot } from "../lib/inspection";
import type { Track } from "../lib/monitor";
import { Conversation } from "./Conversation";
import type { Capabilities } from "../lib/types";
import { MonitorReports } from "./MonitorReports";
import { SessionHistory } from "./SessionHistory";
import { MonitorTrack } from "./MonitorTrack";
import { Button, Card, Pill } from "./ui";

const color = (index: number) => SPEAKER_COLORS[index % SPEAKER_COLORS.length];

function PublishHelp() {
  return (
    <Card title="Waiting for external audio" className="monitor-publish-help">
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
  const [live, setLive] = useState<Snapshot>({ tracks: [], history: new Map() });
  const { tracks } = live;
  const [status, setStatus] = useState("Connecting…");
  const [frozen, setFrozen] = useState<Snapshot | null>(null);
  const [cursor, setCursor] = useState<{ source: string; time: number } | null>(null);
  useEffect(() => {
    const feed = new EventSource("/v1/monitor");
    feed.onmessage = (event) => {
      const next: Track[] = JSON.parse(event.data);
      setStatus("Connected");
      setLive((previous) => advance(previous, next));
    };
    feed.onerror = () => {
      setStatus("Reconnecting…");
      setLive({ tracks: [], history: new Map() });
    };
    return () => feed.close();
  }, []);

  const { tracks: shown, history } = frozen ?? live;
  function toggleFreeze() {
    setCursor(null);
    setFrozen(frozen ? null : live);
  }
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
            <Button onClick={toggleFreeze}>{frozen ? "Resume" : "Freeze view"}</Button>
          </div>
        )}
      </div>
      <SessionHistory publishing={tracks.map((t) => t.session_id).join()} />
      {sources.map((source) => {
        const group = shown.filter((t) => t.source === source);
        const selected = cursor?.source === source ? cursor.time : undefined;
        return (
          <div key={source} className="space-y-3">
            <Conversation
              mode={frozen ? "frozen" : "live"}
              source={source}
              tracks={group}
              history={history}
              cursor={selected}
              inspect={(time) => {
                if (!frozen) setFrozen(live);
                setCursor({ source, time });
              }}
            />
            <div className={`grid gap-4 ${group.length > 1 ? "lg:grid-cols-2" : ""}`}>
              {group.map((t, i) => (
                <MonitorTrack
                  key={t.session_id}
                  color={color(i)}
                  track={t}
                  caps={caps}
                  active={!frozen}
                  cursor={selected}
                  readings={history.get(t.session_id)}
                />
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
