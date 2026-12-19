import { position, type Track } from "./monitor";

// The HTTP monitor emits one level measurement per 200 ms of source audio.
export const PERIOD_MS = 200;
export const STALE_MS = 2_000;
export type TimelineMode = "live" | "frozen" | "review";
const WINDOW_MS = 20_000;

export interface Reading {
  end: number;
  rms: number;
  out: number;
  floor: number;
  vad: number | null;
  peak?: number;
  snr: number | null;
  clipped?: number;
  processing?: number;
  enhancer?: string;
  mix?: number;
}

export function chartPoint(r: Reading) {
  return { t: r.end / 1000, inDb: r.rms, outDb: r.out, floorIn: r.floor, vad: r.vad };
}

export type Readings = Map<string, Reading[]>;
export type Snapshot = { tracks: Track[]; history: Readings };

/** Retain scalar measurements only. Existing snapshots stay immutable while inspecting. */
export function advance(previous: Snapshot, tracks: Track[]): Snapshot {
  const history: Readings = new Map();
  for (const track of tracks) {
    const input = track.input;
    if (!input || track.t_s == null) continue;
    const end = Math.round(position(track) * 1000);
    const past = previous.history.get(track.session_id) ?? [];
    const last = past.at(-1);
    if (last?.end === end) {
      history.set(track.session_id, past);
      continue;
    }
    const reading: Reading = {
      end,
      rms: input.rms_dbfs,
      out: track.output?.rms_dbfs ?? input.rms_dbfs,
      floor: input.noise_floor_dbfs,
      vad: track.vad?.max_prob ?? null,
      peak: input.peak_dbfs,
      snr: input.snr_db,
      clipped: input.clipped_samples,
      processing: track.latency?.processing_ms,
    };
    const recent = last && last.end > end ? [] : past.filter((p) => p.end > end - WINDOW_MS);
    history.set(track.session_id, [...recent, reading].slice(-WINDOW_MS / PERIOD_MS));
  }
  return { tracks, history };
}

/** Choose only a window covering this instant. Never carry levels across a missing update. */
export function readingAt(readings: Reading[], seconds: number) {
  const ms = Math.round(seconds * 1000);
  return readings.find((r) => r.end - PERIOD_MS <= ms && ms < r.end);
}

/** Intervals with no observed levels, including late joins and lagging tracks. */
export function unmeasured(readings: Reading[], start: number, end: number, mode: TimelineMode) {
  const missing: { start: number; end: number }[] = [];
  let next = Math.round(start * 1000);
  const until = Math.round(end * 1000);
  for (const reading of readings) {
    if (next >= until) break;
    const from = Math.min(until, reading.end - PERIOD_MS);
    if (from > next) missing.push({ start: next / 1000, end: from / 1000 });
    next = Math.max(next, reading.end);
  }
  // Live tracks arrive independently. A short open tail is still pending.
  // A later reading confirms any gap inside the timeline immediately.
  const last = readings.at(-1);
  const pending = mode === "live" && (!last || until - last.end < STALE_MS);
  if (!pending && next < until) missing.push({ start: next / 1000, end: until / 1000 });
  return missing;
}
