import { describe, expect, it } from "vitest";
import { advance, readingAt, unmeasured, type Snapshot } from "./inspection";
import { speechTimeline, type Track } from "./monitor";

const empty: Snapshot = { tracks: [], history: new Map() };
const sample = (t: number, id = "a", offset = 0): Track => ({
  session_id: id,
  source: "demo",
  track: id,
  sample_rate: 16000,
  offset_ms: offset,
  t_s: t,
  recording: false,
  input: { rms_dbfs: -30, peak_dbfs: -4, noise_floor_dbfs: -66, snr_db: 21, clipped_samples: 2 },
  clipped_samples: 80,
});

describe("window inspection", () => {
  it("indexes windows by source time and uses per-window clipping", () => {
    const a = sample(0.2, "a", 100);
    const b = sample(0.4, "b");
    const batch = advance(empty, [a, b]);
    const first = batch.history.get("a")!;
    expect(readingAt(first, 0.099)).toBeUndefined();
    expect(readingAt(first, 0.1)?.clipped).toBe(2);
    expect(readingAt(first, 0.25)?.rms).toBe(-30);
    expect(readingAt(first, 0.3)).toBeUndefined();
    expect(readingAt(batch.history.get("b")!, 0.25)?.rms).toBe(-30);
  });
  it("does not synthesize silence or interpolate across a missed window", () => {
    const initial = advance(empty, [sample(0.2)]);
    const repeated = advance(initial, [sample(0.2)]);
    const now = advance(repeated, [sample(0.6)]);
    expect(repeated.history.get("a")).toBe(initial.history.get("a"));
    expect(readingAt(now.history.get("a")!, 0.3)).toBeUndefined();
    expect(initial.history.get("a")).toHaveLength(1);
  });
  it("marks late arrival, skipped readings and a track lagging behind the other", () => {
    const a = advance(empty, [sample(0.4)]);
    const b = advance(a, [sample(0.8)]);
    const levels = b.history.get("a")!;
    expect(unmeasured(levels, 0, 1, "frozen")).toEqual([
      { start: 0, end: 0.2 },
      { start: 0.4, end: 0.6 },
      { start: 0.8, end: 1 },
    ]);
    expect(unmeasured(levels, 0.623, 0.789, "review")).toEqual([]);
    expect(unmeasured(levels, 2.2, 2.4, "review")).toEqual([{ start: 2.2, end: 2.4 }]);
    expect(unmeasured([], 0, 0, "review")).toEqual([]);
  });
  it("keeps the live edge clean when two publishers alternate every update", () => {
    let state = empty;
    for (let i = 1; i <= 125; i++) {
      const t = i / 5;
      for (const peer of [(i - 1) / 5, t]) {
        state = advance(state, [sample(t), sample(peer, "b")]);
        for (const levels of state.history.values()) {
          expect(unmeasured(levels, Math.max(0, t - 20), t, "live")).toEqual([]);
        }
      }
    }
    expect(unmeasured([], 0, 0.2, "live")).toEqual([]);
  });
  it("keeps confirmed holes and stalls visible without inventing late measurements", () => {
    const a = advance(empty, [sample(0.4)]);
    const levels = advance(a, [sample(0.8)]).history.get("a")!;
    const holes = [
      { start: 0, end: 0.2 },
      { start: 0.4, end: 0.6 },
    ];
    expect(unmeasured(levels, 0, 1, "live")).toEqual(holes);
    expect(readingAt(levels, 0.9)).toBeUndefined();
    expect(unmeasured(levels, 0, 2.8, "live")).toEqual([...holes, { start: 0.8, end: 2.8 }]);
    for (const mode of ["frozen", "review"] as const) {
      expect(unmeasured(levels, 0, 1, mode)).toEqual([...holes, { start: 0.8, end: 1 }]);
    }
  });
  it("clears old readings on clock rewind without mutating a frozen snapshot", () => {
    const earlier = advance(empty, [sample(4)]);
    const reset = advance(earlier, [sample(0.2)]);
    expect(reset.history.get("a")?.map((r) => r.end)).toEqual([200]);
    expect(earlier.history.get("a")?.map((r) => r.end)).toEqual([4000]);
  });
  it("bounds scalar history and releases ended sessions", () => {
    let previous = empty;
    for (let i = 1; i <= 150; i++) {
      previous = advance(previous, [
        { ...sample(i / 5), mel: { frames: 1, n_mels: 1, data: "dummy", hop_s: 0.01, db_range: [-80, 0] } },
      ]);
    }
    const readings = previous.history.get("a")!;
    expect(readings).toHaveLength(100);
    expect(readings[0].end).toBe(10200);
    expect(readings[0]).not.toHaveProperty("mel");
    expect(advance(previous, [sample(0.2, "b")]).history.has("a")).toBe(false);
    expect(advance(previous, []).history.size).toBe(0);
  });
  it("selects the latest overlap and the latest true pause", () => {
    const a = {
      ...sample(10),
      events: [
        { event: "speech_start", t_s: 1 },
        { event: "speech_end", t_s: 3 },
        { event: "speech_start", t_s: 6 },
        { event: "speech_end", t_s: 9 },
      ],
    } as Track;
    const b = {
      ...sample(10, "b"),
      events: [
        { event: "speech_start", t_s: 2 },
        { event: "speech_end", t_s: 4 },
        { event: "speech_start", t_s: 7 },
        { event: "speech_end", t_s: 8 },
      ],
    } as Track;
    const result = speechTimeline([a, b]);
    expect(result.lastGap).toEqual({ start: 4, end: 6 });
    expect(result.overlaps).toEqual([
      { start: 2, end: 3 },
      { start: 7, end: 8 },
    ]);
  });
});
