// Pure helpers (unit-tested): PCM conversion, mel decoding, colour maps, formatting.

import type { EnhancerCapability } from "./types";

export function floatToS16(x: Float32Array): ArrayBuffer {
  const out = new Int16Array(x.length);
  for (let i = 0; i < x.length; i++) {
    const v = Math.max(-1, Math.min(1, x[i]));
    out[i] = Math.round(v * 32767);
  }
  return out.buffer;
}

export function s16ToFloat(buf: ArrayBuffer): Float32Array {
  const pcm = new Int16Array(buf);
  const out = new Float32Array(pcm.length);
  for (let i = 0; i < pcm.length; i++) out[i] = pcm[i] / 32768;
  return out;
}

export function decodeBase64(b64: string): Uint8Array {
  const bin = atob(b64);
  const out = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) out[i] = bin.charCodeAt(i);
  return out;
}

/** 256-entry RGB lookup interpolated from "magma"-like control points. */
export function buildColormap(stops: [number, number, number][] = MAGMA): Uint8Array {
  const lut = new Uint8Array(256 * 3);
  for (let i = 0; i < 256; i++) {
    const t = (i / 255) * (stops.length - 1);
    const k = Math.min(Math.floor(t), stops.length - 2);
    const f = t - k;
    for (let c = 0; c < 3; c++) {
      lut[i * 3 + c] = Math.round(stops[k][c] + (stops[k + 1][c] - stops[k][c]) * f);
    }
  }
  return lut;
}

export const MAGMA: [number, number, number][] = [
  [0, 0, 4],
  [28, 16, 68],
  [79, 18, 123],
  [129, 37, 129],
  [181, 54, 122],
  [229, 80, 100],
  [251, 135, 97],
  [254, 194, 135],
  [252, 253, 191],
];

export const COLORMAP = buildColormap();

/**
 * Paint quantised mel frames (row-major frames × nMels, uint8) into an ImageData block.
 * Low mel bins go at the bottom. Returns the image (width = frames, height = nMels).
 */
export function melToImage(q: Uint8Array, frames: number, nMels: number, lut = COLORMAP): ImageData {
  const img = new ImageData(Math.max(frames, 1), Math.max(nMels, 1));
  for (let f = 0; f < frames; f++) {
    for (let m = 0; m < nMels; m++) {
      const v = q[f * nMels + m];
      const y = nMels - 1 - m;
      const o = (y * frames + f) * 4;
      img.data[o] = lut[v * 3];
      img.data[o + 1] = lut[v * 3 + 1];
      img.data[o + 2] = lut[v * 3 + 2];
      img.data[o + 3] = 255;
    }
  }
  return img;
}

export const fmt = {
  db: (v: number | null | undefined, digits = 1) =>
    v == null || !Number.isFinite(v) ? "—" : `${v.toFixed(digits)} dB`,
  ms: (v: number | null | undefined) =>
    v == null ? "—" : v >= 1000 ? `${(v / 1000).toFixed(2)} s` : `${v.toFixed(v < 10 ? 1 : 0)} ms`,
  pct: (v: number | null | undefined) => (v == null ? "—" : `${(v * 100).toFixed(1)}%`),
  signed: (v: number | null | undefined, digits = 2) =>
    v == null ? "—" : `${v > 0 ? "+" : ""}${v.toFixed(digits)}`,
  time: (s: number) => {
    const m = Math.floor(s / 60);
    return `${m}:${(s - m * 60).toFixed(1).padStart(4, "0")}`;
  },
};

/** Stable speaker colours (order of first appearance). */
export const SPEAKER_COLORS = ["#22d3ee", "#a78bfa", "#f59e0b", "#34d399", "#f472b6", "#60a5fa"];

export function speakerColor(label: string, all: string[]): string {
  const i = Math.max(0, all.indexOf(label));
  return SPEAKER_COLORS[i % SPEAKER_COLORS.length];
}

export const STAGE_COLORS: Record<string, string> = {
  decode: "#64748b",
  diagnostics_pre: "#0ea5e9",
  enhance: "#22d3ee",
  vad: "#a78bfa",
  diarization: "#f59e0b",
  profiling: "#34d399",
  diagnostics_post: "#38bdf8",
  resample: "#94a3b8",
  metrics: "#f472b6",
};

export function stageColor(stage: string): string {
  if (stage.startsWith("enhance") || stage.startsWith("stream")) return STAGE_COLORS.enhance;
  if (stage.startsWith("post-session")) return STAGE_COLORS.diarization;
  return STAGE_COLORS[stage] ?? "#71717a";
}

export const PRESET_LABELS: Record<string, string> = {
  wav_16k_pcm16: "WAV 16 kHz PCM (ASR)",
  wav_8k_pcm16: "WAV 8 kHz PCM",
  wav_48k_pcm24: "WAV 48 kHz 24-bit",
  flac_16k: "FLAC 16 kHz",
  ulaw_8k: "G.711 μ-law 8 kHz (raw)",
  alaw_8k: "G.711 A-law 8 kHz (raw)",
  wav_ulaw_8k: "G.711 μ-law 8 kHz (WAV)",
  wav_alaw_8k: "G.711 A-law 8 kHz (WAV)",
  raw_16k_s16le: "Raw PCM S16LE 16 kHz",
  mp3_16k: "MP3 16 kHz",
  opus_16k: "Opus 16 kHz",
  opus_48k: "Opus 48 kHz",
};

/** Presets in PRESET_LABELS order (ASR → telephony → compressed), unknown ones last. */
export function orderPresets(presets: string[]): string[] {
  const order = Object.keys(PRESET_LABELS);
  const rank = (p: string) => (order.includes(p) ? order.indexOf(p) : order.length);
  return [...presets].sort((a, b) => rank(a) - rank(b) || a.localeCompare(b));
}

export const ENHANCER_LABELS: Record<string, string> = {
  none: "Bypass (no enhancement)",
  gtcrn: "GTCRN · ONNX · 16 kHz",
  rnnoise: "RNNoise · 48 kHz",
  deepfilternet3: "DeepFilterNet3 · 48 kHz",
  auto: "Auto · ASR-aware router",
};

export const MIX_OPTIONS = [
  { value: 0.25, label: "25%", title: "25% enhanced + 75% raw" },
  { value: 0.5, label: "50%", title: "50% enhanced + 50% raw" },
  { value: 1, label: "100%", title: "fully enhanced" },
];

export function enhancerOptions(backends: Record<string, EnhancerCapability> | undefined, streaming: boolean) {
  return Object.entries(backends ?? { gtcrn: null, rnnoise: null, deepfilternet3: null }).map(([name, c]) => {
    const offline = streaming && !c?.streaming;
    return {
      value: name,
      label: (ENHANCER_LABELS[name] ?? name) + (c && !c.available ? " (unavailable)" : offline && c ? " (offline only)" : ""),
      disabled: offline || !!c && !c.available,
      title: c?.reason,
    };
  });
}
