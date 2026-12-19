import { useEffect } from "react";
import { ctx2d, useCanvas } from "../hooks/useCanvas";
import type { SpeechSegment } from "../lib/types";

interface Props {
  peaks: { min: number[]; max: number[] };
  duration: number;
  color: string;
  label: string;
  playhead?: number;
  vad?: SpeechSegment[];
  onSeek?: (t: number) => void;
  height?: number;
}

/** Min/max envelope (one column per peak bucket) with VAD shading and a playhead. */
export function Waveform({ peaks, duration, color, label, playhead, vad, onSeek, height = 96 }: Props) {
  const { ref, size } = useCanvas(height);

  useEffect(() => {
    const c = ctx2d(ref.current, size.dpr);
    if (!c || !size.w) return;
    const { w, h } = size;
    c.clearRect(0, 0, w, h);
    const mid = h / 2;
    if (vad?.length && duration > 0) {
      c.fillStyle = "rgba(167, 139, 250, 0.09)";
      for (const s of vad) c.fillRect((s.start_s / duration) * w, 0, ((s.end_s - s.start_s) / duration) * w, h);
    }
    c.strokeStyle = "rgba(255,255,255,0.06)";
    c.beginPath();
    c.moveTo(0, mid);
    c.lineTo(w, mid);
    c.stroke();
    const n = peaks.min.length;
    c.fillStyle = color;
    for (let x = 0; x < w; x++) {
      const i = Math.min(n - 1, Math.floor((x / w) * n));
      const top = mid - peaks.max[i] * mid * 0.95;
      const bot = mid - peaks.min[i] * mid * 0.95;
      c.fillRect(x, top, 1, Math.max(1, bot - top));
    }
    if (playhead != null && duration > 0) {
      const x = (playhead / duration) * w;
      c.fillStyle = "#fafafa";
      c.fillRect(x, 0, 1.5, h);
    }
  }, [peaks, duration, color, playhead, vad, size, ref]);

  return (
    <div className="relative">
      <span className="pointer-events-none absolute left-2 top-1.5 z-10 rounded bg-zinc-950/70 px-1.5 py-0.5 text-[10px] font-medium uppercase tracking-wider text-zinc-400">
        {label}
      </span>
      <canvas
        ref={ref}
        style={{ width: "100%", height }}
        className="block cursor-crosshair rounded-md bg-zinc-950/60"
        onClick={(e) => {
          if (!onSeek) return;
          const r = e.currentTarget.getBoundingClientRect();
          onSeek(((e.clientX - r.left) / r.width) * duration);
        }}
      />
    </div>
  );
}
