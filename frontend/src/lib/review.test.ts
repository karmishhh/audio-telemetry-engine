import { describe, it, expect } from "vitest";
import { parseReview, reviewEvents } from "./review";

const file = {
  source: "call",
  started: 123,
  duration_s: 42,
  tracks: [
    {
      track: "caller",
      session_id: "first",
      source: "call",
      t_s: 42,
      offset_ms: 0,
      sample_rate: 16000,
      events: [
        { event: "speech_start", t_s: 0.1 },
        { event: "speech_end", t_s: 1 },
      ],
      readings: [200, 400, 42000].map((end) => ({
        end,
        rms: -24,
        out: -30,
        floor: -50,
        enhancer: "none",
        clipped: end < 500 ? 1 : 0,
      })),
    },
  ],
};
describe("post-call review", () => {
  it("preserves early speech and combines consecutive clipped windows", () => {
    const review = parseReview(JSON.stringify(file));
    expect(reviewEvents(review.tracks).map((e) => e.label)).toEqual(["caller · Speech", "caller · Clipping"]);
  });
  it("rejects mismatched clocks, invalid tracks and nonnumeric measurements", () => {
    for (const bad of [
      { ...file, duration_s: 20 },
      { ...file, tracks: [] },
      { ...file, tracks: [...file.tracks, ...file.tracks] },
      { ...file, tracks: [{ ...file.tracks[0], readings: [{ ...file.tracks[0].readings[2], rms: "-12" }] }] },
    ])
      expect(() => parseReview(JSON.stringify(bad))).toThrow();
  });
});
