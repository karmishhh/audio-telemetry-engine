import type { EnhancerName, LevelStats, MelPayload, TelemetryMsg } from "./types";

export interface Track {
  session_id: string;
  source: string;
  track: string;
  sample_rate: number;
  offset_ms: number;
  recording: boolean;
  at_limit?: boolean;
  t_s?: number;
  input?: LevelStats;
  output?: LevelStats;
  mel?: MelPayload;
  mel_out?: MelPayload;
  vad?: TelemetryMsg["vad"];
  events?: { event: "speech_start" | "speech_end"; t_s: number }[];
  clipped_samples?: number;
  latency?: TelemetryMsg["latency"];
  enhancer?: EnhancerName;
  enhancer_mix?: number;
  error?: string;
}

export interface MonitorReports {
  processing: Track[];
  reports: (Track & { job_id: string; created: number; duration_s: number; truncated: boolean })[];
}

export const position = (track: Track) => track.offset_ms / 1000 + (track.t_s ?? 0);

interface Span {
  start: number;
  end: number;
}

/** Use the publisher's audio clock, including when two tracks arrive out of order. */
export function speechTimeline(tracks: Track[], seconds = 20) {
  const end = Math.max(...tracks.map(position), 0);
  const start = Math.max(0, end - seconds);
  const edges: { t: number; change: number; name: string }[] = [];
  const rows = tracks.map((track) => {
    const spans: Span[] = [];
    let onset: number | undefined;
    function add(until: number) {
      if (onset == null || until <= start) return;
      const from = Math.max(onset, start);
      if (from >= until) return;
      spans.push({ start: from, end: until });
      edges.push({ t: from, change: 1, name: track.session_id }, { t: until, change: -1, name: track.session_id });
    }
    for (const event of track.events ?? []) {
      const t = event.t_s + track.offset_ms / 1000;
      if (event.event === "speech_start") onset = t;
      else {
        add(t);
        onset = undefined;
      }
    }
    if (track.vad?.in_speech) add(position(track));
    return spans;
  });

  // Count time with two or more speakers once, even if three tracks overlap.
  edges.sort((a, b) => a.t - b.t || a.change - b.change);
  let active = 0,
    overlap = 0,
    prev = start;
  const overlaps: Span[] = [];
  const gaps: Span[] = [];
  let lastSpeaker: string | undefined;
  for (const edge of edges) {
    if (active > 1 && edge.t > prev) {
      overlap += edge.t - prev;
      const last = overlaps.at(-1);
      if (last?.end === prev) last.end = edge.t;
      else overlaps.push({ start: prev, end: edge.t });
    }
    if (active === 0 && lastSpeaker && lastSpeaker !== edge.name && edge.t > prev) {
      gaps.push({ start: prev, end: edge.t });
    }
    active += edge.change;
    prev = edge.t;
    lastSpeaker = edge.name;
  }
  const lastGap = gaps.at(-1);
  const gap = lastGap && lastGap.end - lastGap.start;
  return { start, end, rows, overlap, overlaps, gaps, gap, lastGap };
}
