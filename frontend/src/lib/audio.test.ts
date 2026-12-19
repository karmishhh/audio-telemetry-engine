import { describe, expect, it } from "vitest";
import { buildColormap, decodeBase64, floatToS16, fmt, MAGMA, orderPresets, s16ToFloat } from "./audio";

describe("PCM conversion", () => {
  it("round-trips float → s16 → float within one LSB and clips", () => {
    const x = new Float32Array([0, 0.5, -0.5, 1, -1, 1.7, -3]);
    const y = s16ToFloat(floatToS16(x));
    expect(Array.from(y.slice(0, 5)).map((v) => Math.round(v * 1000) / 1000)).toEqual([0, 0.5, -0.5, 1, -1]);
    expect(y[5]).toBeCloseTo(32767 / 32768, 6); // clipped, not wrapped
    expect(y[6]).toBeCloseTo(-32767 / 32768, 6);
  });

  it("emits little-endian int16 bytes matching the server's pcm_s16le", () => {
    const bytes = new Uint8Array(floatToS16(new Float32Array([0.25])));
    expect(Array.from(bytes)).toEqual([0x00, 0x20]); // round(0.25 * 32767) = 8192 = 0x2000 (LE)
  });
});

describe("mel payload decoding", () => {
  it("decodes base64 uint8 exactly", () => {
    expect(Array.from(decodeBase64(btoa(String.fromCharCode(0, 128, 255))))).toEqual([0, 128, 255]);
  });

  it("colormap spans the control points end to end", () => {
    const lut = buildColormap();
    expect(lut.length).toBe(768);
    expect(Array.from(lut.slice(0, 3))).toEqual(MAGMA[0]);
    expect(Array.from(lut.slice(765))).toEqual(MAGMA[MAGMA.length - 1]);
  });
});

describe("formatting & ordering", () => {
  it("formats durations and deltas", () => {
    expect(fmt.ms(4.5)).toBe("4.5 ms");
    expect(fmt.ms(1530)).toBe("1.53 s");
    expect(fmt.signed(1.234, 1)).toBe("+1.2");
    expect(fmt.time(65.25)).toBe("1:05.3");
  });

  it("orders presets ASR-first and keeps unknown ones", () => {
    expect(orderPresets(["opus_48k", "zzz_custom", "ulaw_8k", "wav_16k_pcm16"])).toEqual([
      "wav_16k_pcm16",
      "ulaw_8k",
      "opus_48k",
      "zzz_custom",
    ]);
  });
});
