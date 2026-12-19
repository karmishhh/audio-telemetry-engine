import type { Reading } from "./inspection";
import { PERIOD_MS } from "./inspection";
import { speechTimeline, type Track } from "./monitor";
import { fmt } from "./audio";

export interface Summary {
  id: string;
  source: string;
  started: number;
  expires: number;
  duration_s: number;
  labels: string[];
  interrupted: boolean;
  truncated: boolean;
}
export interface SessionList {
  limit_s: number;
  ttl_s: number;
  sessions: Summary[];
}
export interface Review extends Summary {
  tracks: (Track & { readings: Reading[] })[];
}

/** Group consecutive clipped windows and retain all turn changes, including early ones. */
export function reviewEvents(tracks: Review["tracks"]) {
  const { overlaps, gaps, rows } = speechTimeline(tracks, Infinity);
  const events: { at: number; label: string; value: string }[] = [];
  for (const { start, end } of overlaps)
    events.push({ at: (start + end) / 2, label: "Overlap", value: fmt.ms((end - start) * 1000) });
  for (const { start, end } of gaps)
    events.push({ at: (start + end) / 2, label: "Gap", value: fmt.ms((end - start) * 1000) });
  for (const [i, t] of tracks.entries()) {
    for (const span of rows[i])
      events.push({
        at: span.start,
        label: t.track + " · Speech",
        value: fmt.ms((span.end - span.start) * 1000),
      });
    let last = -Infinity;
    for (const r of t.readings) {
      if (!r.clipped) continue;
      if (r.end - last > PERIOD_MS)
        events.push({
          at: (r.end - PERIOD_MS / 2) / 1000,
          label: t.track + " · Clipping",
          value: "",
        });
      last = r.end;
    }
  }
  return events.sort((a, b) => a.at - b.at);
}

/** Local files never identify a server resource. Validate before drawing or formatting. */
export function parseReview(text: string): Review {
  const session = JSON.parse(text) as Review;
  function check(valid: unknown): asserts valid {
    if (!valid) throw new Error("Invalid Monitor session");
  }
  function label(value: unknown) {
    return typeof value === "string" && /^[a-zA-Z0-9_.-]{1,64}$/.test(value);
  }
  const optional = (v: unknown) => v == null || Number.isFinite(v);
  check(session && label(session.source) && Number.isFinite(session.started));
  check(Array.isArray(session.tracks) && session.tracks.length > 0 && session.tracks.length <= 64);
  let count = 0;
  let eventCount = 0;
  let end = 0;
  const ids = new Set<string>();
  for (const t of session.tracks) {
    check(label(t.track) && label(t.session_id) && !ids.has(t.session_id));
    ids.add(t.session_id);
    check(t.source === session.source && Number.isFinite(t.sample_rate) && t.sample_rate > 0);
    check(Number.isInteger(t.offset_ms) && t.offset_ms >= 0 && Number.isFinite(t.t_s));
    check(!t.vad || (typeof t.vad.in_speech === "boolean" && Number.isFinite(t.vad.speech_ratio)));
    check(Array.isArray(t.events) && Array.isArray(t.readings) && t.readings.length);
    eventCount += t.events.length;
    count += t.readings.length;
    check(count <= 36000 && eventCount <= 72000);
    let previous = 0;
    for (const e of t.events) {
      check(
        (e.event === "speech_start" || e.event === "speech_end") &&
          Number.isFinite(e.t_s) &&
          e.t_s >= previous &&
          e.t_s <= 3600,
      );
      previous = e.t_s;
    }
    previous = t.offset_ms;
    for (const r of t.readings) {
      check(Number.isInteger(r.end) && r.end > previous && r.end <= 3600000);
      check([r.rms, r.out, r.floor].every(Number.isFinite));
      check([r.vad, r.peak, r.processing, r.snr, r.mix, r.clipped].every(optional) && label(r.enhancer));
      previous = r.end;
    }
    check(Math.round(t.t_s! * 1000) + t.offset_ms === previous);
    end = Math.max(end, previous);
  }
  check(Number.isFinite(session.duration_s) && Math.round(session.duration_s * 1000) === end);
  return session;
}
