import { fmt, SPEAKER_COLORS } from "../lib/audio";
import { PERIOD_MS, readingAt, unmeasured, type Readings, type TimelineMode } from "../lib/inspection";
import { speechTimeline, type Track } from "../lib/monitor";

interface Props {
  tracks: Track[];
  source: string;
  history: Readings;
  cursor?: number;
  mode: TimelineMode;
  inspect: (time: number) => void;
}

const color = (i: number) => SPEAKER_COLORS[i % SPEAKER_COLORS.length];
const jump =
  "rounded-md border border-zinc-700/80 bg-zinc-800/50 px-2.5 py-1.5 hover:border-cyan-400 hover:text-zinc-100 disabled:border-transparent disabled:bg-transparent disabled:text-zinc-500";
const stripes = "repeating-linear-gradient(120deg, transparent 0 3px, rgb(212 212 216 / 0.35) 3px 5px)";
const mid = (span: { start: number; end: number }) => (span.start + span.end) / 2;

export function Conversation({ tracks, source, history, cursor, inspect, mode }: Props) {
  const review = mode === "review";
  const { start, end, rows, lastGap, gap, overlap, overlaps } = speechTimeline(tracks, review ? Infinity : 20);
  const length = Math.max(0.001, end - start);
  const pct = (time: number) => (100 * time) / length + "%";
  const recent = tracks.map((t) => history.get(t.session_id) ?? []);
  const missing = recent.map((r) => unmeasured(r, start, end, mode));
  const clips = recent.map((r) => r.filter((v) => v.clipped && v.end > start * 1000));
  const latestClip = Math.max(...clips.map((c) => c.at(-1)?.end ?? 0));
  const clipped = clips.flat().reduce((n, r) => n + (r.clipped ?? 0), 0);
  const latestOverlap = overlaps.at(-1);
  const canCompare = tracks.length > 1 && tracks.every((t) => t.vad);
  const seek = (t: number) => inspect(Math.max(start, Math.min(end - 0.001, t)));
  const playhead = cursor ?? Math.max(start, end - PERIOD_MS / 2000);
  return (
    <section className="rounded-xl border border-zinc-800 bg-zinc-900/60 px-4 py-3">
      <div className="mb-3 flex flex-wrap items-center justify-between gap-2 text-xs text-zinc-400">
        <div className="flex items-center gap-3">
          <h2 className="break-all font-mono font-semibold text-zinc-100">{source}</h2>
          <span>
            {review ? "Duration" : "Audio time"} <b className="font-mono text-zinc-200">{fmt.time(end)}</b>
          </span>
        </div>
        <div className="flex flex-wrap items-center gap-2">
          {canCompare && (
            <>
              <button
                className={jump}
                disabled={!lastGap}
                title="Inspect the last pause between tracks"
                onClick={() => lastGap && seek(mid(lastGap))}
              >
                Last gap <b className="ml-1 font-mono text-zinc-200">{gap == null ? "—" : fmt.ms(gap * 1000)}</b>
              </button>
              <button
                className={jump}
                disabled={!latestOverlap}
                title="Total overlapping speech in view. Jump to the last overlap."
                onClick={() => latestOverlap && seek(mid(latestOverlap))}
              >
                Overlap{" "}
                <b className={latestOverlap ? "ml-1 font-mono text-amber-300" : "ml-1 font-mono"}>
                  {fmt.ms(overlap * 1000)}
                </b>
              </button>
            </>
          )}
          <button
            className={jump}
            disabled={!clipped}
            title="Clipped samples in received windows. Jump to the latest affected window."
            onClick={() => seek((latestClip - PERIOD_MS / 2) / 1000)}
          >
            Clipped in view <b className={clipped ? "ml-1 font-mono text-rose-300" : "ml-1 font-mono"}>{clipped}</b>
          </button>
        </div>
      </div>
      <div className="relative">
        {tracks.map((track, i) => (
          <div key={track.session_id} className="my-1.5 flex items-center gap-3">
            <span className="w-20 shrink-0 truncate font-mono text-xs" style={{ color: color(i) }}>
              {track.track}
            </span>
            <div className="relative h-5 flex-1 overflow-hidden rounded bg-zinc-800/80">
              {rows[i].map((s) => (
                <div
                  key={s.start}
                  className="absolute h-full rounded-sm opacity-80"
                  style={{ left: pct(s.start - start), width: pct(s.end - s.start), background: color(i) }}
                />
              ))}
              {rows[i].flatMap((speech) =>
                overlaps
                  .filter((s) => s.start < speech.end && s.end > speech.start)
                  .map((s) => {
                    const from = Math.max(s.start, speech.start);
                    return (
                      <div
                        key={"overlap-" + from}
                        className="absolute bottom-0 h-[3px] bg-amber-300"
                        style={{ left: pct(from - start), width: pct(Math.min(s.end, speech.end) - from) }}
                      />
                    );
                  }),
              )}
              {clips[i].map((r) => (
                <div
                  key={r.end}
                  className="absolute h-full min-w-0.5 bg-rose-400"
                  style={{ left: pct((r.end - PERIOD_MS) / 1000 - start), width: pct(PERIOD_MS / 1000) }}
                />
              ))}
              {missing[i].map((s) => (
                <div
                  key={"missing-" + s.start}
                  className="absolute h-full"
                  style={{ left: pct(s.start - start), width: pct(s.end - s.start), background: stripes }}
                />
              ))}
              {!track.vad && (
                <span className="absolute left-2 top-0.5 text-[10px] text-zinc-400">
                  {track.input ? "VAD off" : "Waiting"}
                </span>
              )}
            </div>
          </div>
        ))}
        <div className="absolute inset-y-0 left-[92px] right-0 rounded focus-within:ring-1 focus-within:ring-cyan-400">
          {cursor != null && (
            <div
              className="pointer-events-none absolute -inset-y-1 z-10 w-px bg-white shadow-[0_0_5px_black]"
              style={{ left: pct(cursor - start) }}
            >
              <div className="absolute -left-[4px] top-0 size-[9px] rounded-sm bg-white" />
            </div>
          )}
          <input
            type="range"
            min={start}
            max={end}
            step="0.001"
            value={playhead}
            aria-label={"Inspect audio time for " + source}
            aria-valuetext={playhead.toFixed(3) + " seconds"}
            disabled={!end}
            className="absolute inset-0 h-full w-full cursor-crosshair opacity-0"
            onChange={(e) => seek(Number(e.currentTarget.value))}
            onKeyDown={(e) => {
              if (e.key === "ArrowLeft" || e.key === "ArrowRight") {
                e.preventDefault();
                seek(playhead + ((e.key === "ArrowLeft" ? -1 : 1) * PERIOD_MS) / 1000);
              }
            }}
          />
        </div>
      </div>
      <div className="ml-[92px] flex justify-between font-mono text-[10px] text-zinc-500">
        {[0, 0.25, 0.5, 0.75, 1].map((f) => (
          <span key={f}>{fmt.time(start + f * length)}</span>
        ))}
      </div>
      {cursor == null ? (
        <div className="mt-2 flex flex-wrap items-center justify-between gap-2 text-xs text-zinc-400">
          <span>Click the timeline or an event to compare levels. Use the arrow keys to step through time.</span>
          <div className="flex flex-wrap items-center gap-3 text-[11px]">
            {canCompare && <span className="text-amber-300">━ Overlap</span>}
            <span className="text-rose-300">▍ Clipping</span>
            <span className="flex items-center gap-1">
              <span className="inline-block h-2.5 w-4" style={{ background: stripes }} /> No levels
            </span>
          </div>
        </div>
      ) : (
        <>
          <div className="mt-3 flex flex-wrap items-center justify-between gap-2 border-t border-zinc-800 pt-3 text-xs text-zinc-400">
            <span>
              Inspecting <b className="ml-2 font-mono text-sm text-cyan-200">{cursor.toFixed(3)} s</b>
            </span>
            <div className="flex items-center gap-2">
              <button className={jump} onClick={() => seek(cursor - PERIOD_MS / 1000)} disabled={cursor <= start}>
                −{PERIOD_MS} ms
              </button>
              <button
                className={jump}
                onClick={() => seek(cursor + PERIOD_MS / 1000)}
                disabled={cursor >= end - 0.001}
              >
                +{PERIOD_MS} ms
              </button>
            </div>
          </div>
          <div className="mt-2 overflow-x-auto">
            <table className="w-full whitespace-nowrap text-right font-mono text-xs text-zinc-200">
              <thead className="font-sans text-[11px] text-zinc-400">
                <tr>
                  {[
                    "Track",
                    "Speech",
                    "Clipped",
                    "Input RMS",
                    "Peak",
                    "SNR",
                    ...(review ? ["Output RMS", "Enhancer"] : []),
                    "DSP time",
                    "Window (s)",
                  ].map((title) => (
                    <th
                      key={title}
                      className="px-2 py-1 font-medium first:sticky first:left-0 first:bg-zinc-900 first:pl-0 first:text-left"
                    >
                      {title}
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {tracks.map((track, i) => {
                  const sample = readingAt(recent[i], cursor);
                  const speech = rows[i].some((s) => s.start <= cursor && cursor < s.end);
                  const state = speech ? "Speech" : !sample ? "—" : track.vad ? "Silence" : "VAD off";
                  return (
                    <tr className="border-t border-zinc-800/70 [&_td]:px-2 [&_td]:py-2" key={track.session_id}>
                      <th
                        className="sticky left-0 bg-zinc-900 pr-4 text-left font-medium"
                        style={{ color: color(i) }}
                      >
                        {track.track}
                      </th>
                      <td className={speech ? "text-emerald-300" : "text-zinc-400"}>{state}</td>
                      {!sample ? (
                        <td colSpan={review ? 8 : 6} className="text-left text-zinc-500">
                          No levels at this time
                        </td>
                      ) : (
                        <>
                          <td className={sample.clipped ? "font-semibold text-rose-300" : ""}>
                            {sample.clipped ?? "—"}
                          </td>
                          <td>{sample.rms.toFixed(1)} dBFS</td>
                          <td>{sample.peak == null ? "—" : sample.peak.toFixed(1) + " dBFS"}</td>
                          <td>{fmt.db(sample.snr)}</td>
                          {review && (
                            <>
                              <td>{sample.out.toFixed(1)} dBFS</td>
                              <td>
                                {sample.enhancer === "none" ? "Raw" : sample.enhancer + " " + fmt.pct(sample.mix)}
                              </td>
                            </>
                          )}
                          <td>{fmt.ms(sample.processing)}</td>
                          <td className="text-zinc-400">
                            {((sample.end - PERIOD_MS) / 1000).toFixed(3)}–{(sample.end / 1000).toFixed(3)}
                          </td>
                        </>
                      )}
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        </>
      )}
    </section>
  );
}
