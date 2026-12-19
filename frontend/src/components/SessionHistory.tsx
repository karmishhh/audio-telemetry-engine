import { useEffect, useMemo, useRef, useState } from "react";
import { api } from "../lib/api";
import { fmt, SPEAKER_COLORS } from "../lib/audio";
import { chartPoint, PERIOD_MS } from "../lib/inspection";
import { parseReview, reviewEvents, type Review, type SessionList } from "../lib/review";
import { LiveChart, type LiveChartHandle } from "./Charts";
import { Conversation } from "./Conversation";
import { Button, Card, Pill } from "./ui";

function ReviewLevels({
  track,
  color,
  end,
  span,
  cursor,
}: {
  track: Review["tracks"][number];
  color: string;
  end: number;
  span: number;
  cursor: number;
}) {
  const chart = useRef<LiveChartHandle>(null);
  useEffect(() => {
    chart.current?.restore(
      track.readings.filter((r) => r.end / 1000 >= end - span && r.end / 1000 <= end).map(chartPoint),
    );
  }, [track, end, span]);
  return (
    <div>
      <div className="mb-2 flex flex-wrap items-center gap-3 text-xs text-zinc-400">
        <b className="break-all font-mono" style={{ color }}>
          {track.track}
        </b>
        <span>{track.sample_rate / 1000} kHz</span>
        {track.vad && <span>Speech {fmt.pct(track.vad.speech_ratio)}</span>}
      </div>
      <div className="relative">
        <LiveChart ref={chart} interval={PERIOD_MS / 1000} seconds={span} endAt={end} height={74} />
        <div
          className="pointer-events-none absolute inset-y-0 w-px bg-white"
          style={{ right: (100 * (end - cursor)) / span + "%" }}
        />
      </div>
    </div>
  );
}

function ReviewPane({ session }: { session: Review }) {
  const { tracks, source, duration_s: duration } = session;
  const events = useMemo(() => reviewEvents(tracks), [tracks]);
  const history = useMemo(() => new Map(tracks.map((t) => [t.session_id, t.readings])), [tracks]);
  const [cursor, seek] = useState(events[0]?.at ?? tracks[0].readings[0].end / 1000 - 0.1);
  const span = Math.min(20, duration);
  const end = Math.min(duration, Math.max(span, Math.round((cursor + span / 2) * 5) / 5));
  return (
    <div className="space-y-3">
      <Conversation tracks={tracks} source={source} history={history} cursor={cursor} inspect={seek} mode="review" />
      <div className="grid gap-3 lg:grid-cols-[1fr_2fr]">
        <Card title="Events" right={<span className="font-mono text-xs text-zinc-400">{events.length}</span>}>
          <div className="max-h-64 overflow-y-auto">
            {!events.length && <p className="text-xs text-zinc-400">No speech or clipping detected.</p>}
            {events.map((event, i) => (
              <button
                key={i}
                onClick={() => seek(event.at)}
                className={`flex w-full items-center gap-3 rounded-md px-2 py-1.5 text-left text-xs hover:bg-zinc-800 ${cursor === event.at ? "bg-cyan-500/15 text-cyan-200" : "text-zinc-300"}`}
              >
                <span className="font-mono text-zinc-400">{fmt.time(event.at)}</span>
                <span className="break-all">{event.label}</span>
                <span className="ml-auto whitespace-nowrap font-mono text-zinc-400">{event.value}</span>
              </button>
            ))}
          </div>
        </Card>
        <Card
          title="Levels"
          className="min-w-0"
          right={
            <span className="font-mono text-xs text-zinc-400">
              {fmt.time(end - span)} – {fmt.time(end)}
            </span>
          }
        >
          <div className="space-y-3">
            <div className="flex flex-wrap gap-3 text-xs text-zinc-400">
              <span>━ Input</span>
              <span className="text-cyan-300">━ Output</span>
              <span className="text-pink-400">┅ Noise</span>
              <span className="text-violet-300">▮ Voice</span>
            </div>
            {tracks.map((t, i) => (
              <ReviewLevels
                key={t.session_id}
                track={t}
                color={SPEAKER_COLORS[i % SPEAKER_COLORS.length]}
                end={end}
                span={span}
                cursor={cursor}
              />
            ))}
          </div>
        </Card>
      </div>
    </div>
  );
}

export function SessionHistory({ publishing }: { publishing: string }) {
  const [local, setLocal] = useState<Review>();
  const input = useRef<HTMLInputElement>(null);
  const [unavailable, setUnavailable] = useState(false);
  const [expanded, setExpanded] = useState(false);
  const [list, setList] = useState<SessionList>();
  const [id, select] = useState("");
  const [detail, setDetail] = useState<Review>();
  const [error, setError] = useState("");
  useEffect(() => {
    let stop = false;
    let timer: ReturnType<typeof setTimeout>;
    async function refresh() {
      try {
        const data = await api.completedSessions();
        if (stop) return;
        setUnavailable(false);
        setList(data);
        select((key) => (data.sessions.some((s) => s.id === key) ? key : ""));
        if (!data.limit_s) return;
      } catch {
        if (stop) return;
        setUnavailable(true);
        setList(undefined);
        select("");
      }
      timer = setTimeout(refresh, 15000);
    }
    void refresh();
    return () => {
      stop = true;
      clearTimeout(timer);
    };
  }, [publishing]);

  useEffect(() => {
    let stop = false;
    setError("");
    setDetail(undefined);
    if (id)
      api.sessionReview(id).then(
        (result) => {
          if (!stop) setDetail(result);
        },
        (e) => {
          if (!stop) setError(e.message);
        },
      );
    return () => {
      stop = true;
    };
  }, [id]);

  async function remove(key: string) {
    if (!window.confirm("Delete these measurements for all viewers? Separate recordings are unaffected.")) return;
    try {
      await api.deleteReview(key);
      if (key === id) select("");
      setList((prev) => prev && { ...prev, sessions: prev.sessions.filter((s) => s.id !== key) });
    } catch (e) {
      setError((e as Error).message);
    }
  }

  async function openExport(file: File) {
    try {
      if (file.size > 16 * 1024 * 1024) throw new Error("File too large");
      const next = parseReview(await file.text());
      select("");
      setError("");
      setLocal(next);
    } catch {
      setError("Choose a valid Monitor session JSON file up to 16 MB.");
    }
  }

  if (local)
    return (
      <div className="space-y-3">
        <div className="flex flex-wrap items-center justify-between gap-2 text-sm text-zinc-300">
          <span>Local file · {new Date(local.started * 1000).toLocaleString()} · No upload</span>
          <Button onClick={() => setLocal(undefined)}>Close file</Button>
        </div>
        <ReviewPane session={local} />
      </div>
    );
  if (unavailable)
    return (
      <p role="status" className="text-sm text-amber-300">
        Session history unavailable. Retrying…
      </p>
    );
  if (!list) return null;
  if (!list.limit_s) return <p className="text-xs text-zinc-400">Session history is off on this server.</p>;
  const notice = (
    <>
      Shared measurements only · Up to {list.limit_s % 60 === 0 ? list.limit_s / 60 + " min" : list.limit_s + " s"}{" "}
      per call · Expires within {Math.ceil(list.ttl_s / 60)} min of ending
    </>
  );
  if (publishing && !id && !expanded)
    return (
      <button
        type="button"
        aria-expanded={false}
        onClick={() => setExpanded(true)}
        className="flex w-full flex-wrap items-center gap-x-3 gap-y-1 rounded-lg border border-zinc-800 bg-zinc-900/60 px-4 py-2 text-left text-xs text-zinc-400 hover:border-zinc-600"
      >
        <span className="font-medium text-cyan-200">Session history · {list.sessions.length} completed ▸</span>
        <span>Current call available after it ends</span>
      </button>
    );
  return (
    <div className="space-y-3">
      <Card
        title="Session history"
        right={
          <div className="flex flex-wrap items-center gap-2">
            {publishing && (
              <Button
                variant="ghost"
                onClick={() => {
                  select("");
                  setExpanded(false);
                }}
              >
                Collapse
              </Button>
            )}
            <span className="hidden sm:inline">
              <Pill tone="default">No audio</Pill>
            </span>
            <input
              type="file"
              accept=".json,application/json"
              hidden
              ref={input}
              aria-label="Open session JSON"
              onChange={(e) => {
                const file = e.target.files?.[0];
                if (file) void openExport(file);
                e.target.value = "";
              }}
            />
            <Button onClick={() => input.current?.click()}>Open JSON</Button>
          </div>
        }
      >
        <p className="text-xs text-zinc-400">{notice}</p>
        {!list.sessions.length && <p className="mt-2 text-sm text-zinc-300">Completed calls will appear here.</p>}
        <div className="max-h-48 divide-y divide-zinc-800 overflow-y-auto">
          {list.sessions.map((s) => (
            <div key={s.id} className="flex flex-wrap items-center gap-3 py-2 text-xs text-zinc-400">
              <span className="break-all font-mono text-sm text-zinc-100">{s.source}</span>
              <span>{new Date(s.started * 1000).toLocaleString()}</span>
              <span className="font-mono text-zinc-200">{fmt.time(s.duration_s)}</span>
              <span className="max-w-sm truncate">{s.labels.join(" / ")}</span>
              {s.interrupted && <Pill tone="warn">Interrupted</Pill>}
              {s.truncated && <Pill tone="warn">Partial history</Pill>}
              <div className="ml-auto flex items-center gap-2">
                <Button variant={id === s.id ? "default" : "primary"} onClick={() => select(id === s.id ? "" : s.id)}>
                  {id === s.id ? "Close review" : "Review"}
                </Button>
                <a
                  className="text-cyan-300 hover:underline"
                  download={`monitor-${s.id}.json`}
                  href={`/v1/monitor/sessions/${s.id}`}
                >
                  Export JSON
                </a>
                <Button variant="ghost" onClick={() => void remove(s.id)}>
                  Delete
                </Button>
              </div>
            </div>
          ))}
        </div>
        {error && (
          <p role="alert" className="text-sm text-rose-300">
            {error}
          </p>
        )}
      </Card>
      {id && detail?.id === id && <ReviewPane key={id} session={detail} />}
    </div>
  );
}
