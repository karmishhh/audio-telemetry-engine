import { forwardRef, useEffect, useImperativeHandle, useMemo, useRef } from "react";
import { ctx2d, useCanvas } from "../hooks/useCanvas";
import { decodeBase64, melToImage } from "../lib/audio";
import type { MelPayload } from "../lib/types";

// Slaney mel (matches processors/spectral.py): linear < 1 kHz, logarithmic above.
const hzToMel = (f: number) => (f < 1000 ? (3 * f) / 200 : 15 + (27 * Math.log(f / 1000)) / Math.log(6.4));
const MEL_MAX = hzToMel(8000);

function axis(c: CanvasRenderingContext2D, h: number) {
  c.font = "10px ui-monospace, monospace";
  for (const [hz, label] of [[500, "500"], [1000, "1k"], [2000, "2k"], [4000, "4k"]] as const) {
    const y = h * (1 - hzToMel(hz) / MEL_MAX);
    c.fillStyle = "rgba(250,250,250,0.12)";
    c.fillRect(22, y, 6, 1);
    c.fillStyle = "rgba(250,250,250,0.55)";
    c.fillText(label, 3, y + 3);
  }
}

interface StaticProps {
  mel: MelPayload;
  label: string;
  playhead?: number;
  duration?: number;
  height?: number;
  onSeek?: (t: number) => void;
}

/** Full-clip log-mel on a fixed dB scale (before/after are directly comparable). */
export function Spectrogram({ mel, label, playhead, duration, height = 140, onSeek }: StaticProps) {
  const { ref, size } = useCanvas(height);
  const bitmap = useMemo(() => {
    const img = melToImage(decodeBase64(mel.data), mel.frames, mel.n_mels);
    const off = document.createElement("canvas");
    off.width = img.width;
    off.height = img.height;
    off.getContext("2d")!.putImageData(img, 0, 0);
    return off;
  }, [mel]);

  useEffect(() => {
    const c = ctx2d(ref.current, size.dpr);
    if (!c || !size.w) return;
    c.imageSmoothingEnabled = true;
    c.imageSmoothingQuality = "high";
    c.drawImage(bitmap, 0, 0, size.w, size.h);
    axis(c, size.h);
    if (playhead != null && duration) {
      c.fillStyle = "#fafafa";
      c.fillRect((playhead / duration) * size.w, 0, 1.5, size.h);
    }
  }, [bitmap, size, playhead, duration, ref]);

  return (
    <div className="relative">
      <span className="pointer-events-none absolute right-2 top-1.5 z-10 rounded bg-zinc-950/70 px-1.5 py-0.5 text-[10px] font-medium uppercase tracking-wider text-zinc-300">
        {label}
      </span>
      <canvas
        ref={ref}
        style={{ width: "100%", height }}
        className="block cursor-crosshair rounded-md bg-black"
        onClick={(e) => {
          if (!onSeek || !duration) return;
          const r = e.currentTarget.getBoundingClientRect();
          onSeek(((e.clientX - r.left) / r.width) * duration);
        }}
      />
    </div>
  );
}

export interface LiveSpectrogramHandle {
  push: (mel: MelPayload) => void;
  skip: (elapsed: number) => void;
  clear: () => void;
}

/**
 * Scrolling spectrogram for the live stream. New mel columns are painted at the right
 * edge of an off-screen strip (1 px per 10 ms frame), which is blitted onto the visible
 * canvas — no React re-render per frame.
 */
export const LiveSpectrogram = forwardRef<
  LiveSpectrogramHandle,
  { label: string; seconds?: number; height?: number }
>(function LiveSpectrogram({ label, seconds = 8, height = 128 }, handle) {
  const { ref, size } = useCanvas(height);
  const strip = useRef<HTMLCanvasElement | null>(null);

  const ensureStrip = (nMels: number, hop: number) => {
    const cols = Math.round(seconds / hop);
    if (!strip.current || strip.current.width !== cols || strip.current.height !== nMels) {
      const s = document.createElement("canvas");
      s.width = cols;
      s.height = nMels;
      const sc = s.getContext("2d")!;
      sc.fillStyle = "#000004";
      sc.fillRect(0, 0, cols, nMels);
      strip.current = s;
    }
    return strip.current;
  };

  const blit = () => {
    const c = ctx2d(ref.current, size.dpr);
    if (!c || !size.w) return;
    if (strip.current) {
      c.imageSmoothingEnabled = true;
      c.drawImage(strip.current, 0, 0, size.w, size.h);
    } else {
      c.fillStyle = "#000004";
      c.fillRect(0, 0, size.w, size.h);
    }
    axis(c, size.h);
  };

  useImperativeHandle(handle, () => ({
    skip(elapsed) {
      const s = strip.current;
      if (!s) return;
      const sc = s.getContext("2d")!;
      const n = Math.min(s.width, Math.round(elapsed * s.width / seconds));
      if (n < s.width) sc.drawImage(s, -n, 0);
      // An unobserved interval is different from measured silence.
      sc.fillStyle = "#27272a";
      sc.fillRect(s.width - n, 0, n, s.height);
      blit();
    },
    push(mel) {
      if (!mel.frames) return;
      const s = ensureStrip(mel.n_mels, mel.hop_s);
      const sc = s.getContext("2d")!;
      const n = Math.min(mel.frames, s.width);
      sc.drawImage(s, n, 0, s.width - n, s.height, 0, 0, s.width - n, s.height); // scroll
      const img = melToImage(decodeBase64(mel.data), mel.frames, mel.n_mels);
      sc.putImageData(img, s.width - mel.frames, 0);
      blit();
    },
    clear() {
      strip.current = null;
      blit();
    },
  }));

  useEffect(blit, [size]);

  return (
    <div className="relative">
      <span className="pointer-events-none absolute right-2 top-1.5 z-10 rounded bg-zinc-950/70 px-1.5 py-0.5 text-[10px] font-medium uppercase tracking-wider text-zinc-300">
        {label}
      </span>
      <canvas ref={ref} style={{ width: "100%", height }} className="block rounded-md bg-black" />
    </div>
  );
});
