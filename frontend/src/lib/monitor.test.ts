import { describe, expect, it } from "vitest";
import { speechTimeline, type Track } from "./monitor";

const track = (id: string, seconds: number, events: number[], offset = 0): Track => ({
  session_id: id,
  source: "call",
  track: id,
  sample_rate: 16000,
  offset_ms: offset,
  recording: false,
  t_s: seconds,
  events: events.map((t_s, i) => ({ event: i % 2 ? "speech_end" : "speech_start", t_s })),
  vad: { in_speech: events.length % 2 === 1, prob: null, max_prob: null, speech_ratio: 0 },
});

describe("Monitor speech timeline", () => {
  it("aligns on the source clock and measures only gaps between different tracks", () => {
    const a = track("a", 7, [1, 2, 2.5, 3]);
    const b = track("b", 4, [1, 2, 3], 2250);
    const { gap, rows, overlap } = speechTimeline([b, a]);
    expect(gap).toBe(0.25);
    expect(overlap).toBe(0);
    expect(rows[0][1]).toEqual({ start: 5.25, end: 6.25 });
  });

  it("clips to the visible window and counts triple overlap only once", () => {
    const { rows, overlap, start, end } = speechTimeline([
      track("a", 32, [1, 10, 11, 20]),
      track("b", 31, [8, 16]),
      track("c", 32, [14, 17]),
    ]);
    expect([start, end]).toEqual([12, 32]);
    expect(rows[0]).toEqual([{ start: 12, end: 20 }]);
    expect(overlap).toBe(5);
  });

  it("never infers a gap from one track's pauses or from missing VAD", () => {
    const a = track("a", 10, [1, 2, 3, 4]);
    const b = { ...a, session_id: "b", vad: undefined, events: undefined };
    expect(speechTimeline([a, b]).gap).toBeUndefined();
    expect(speechTimeline([a, b]).rows[1]).toEqual([]);
  });
});
