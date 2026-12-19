import { useCallback, useRef } from "react";
import type { LiveChartHandle } from "../components/Charts";
import type { LiveSpectrogramHandle } from "../components/Spectrogram";
import type { TelemetryMsg } from "../lib/types";

type ChartWindow = Pick<TelemetryMsg, "input" | "vad" | "mel_in" | "mel_out"> & Partial<Pick<TelemetryMsg, "output">>;

/** Live pushes every window. Monitor supplies a source clock and may skip windows. */
export function useStreamCharts() {
  const specIn = useRef<LiveSpectrogramHandle>(null);
  const specOut = useRef<LiveSpectrogramHandle>(null);
  const chart = useRef<LiveChartHandle>(null);

  const clear = useCallback(() => {
    specIn.current?.clear();
    specOut.current?.clear();
    chart.current?.clear();
  }, []);

  const push = useCallback((t: number, { input, output, vad, mel_in, mel_out }: ChartWindow) => {
    if (mel_in) specIn.current?.push(mel_in);
    if (mel_out) specOut.current?.push(mel_out);
    chart.current?.push({
      t,
      inDb: input.rms_dbfs,
      outDb: output?.rms_dbfs ?? input.rms_dbfs,
      floorIn: input.noise_floor_dbfs,
      vad: vad?.max_prob ?? null,
    });
  }, []);

  return { specIn, specOut, chart, clear, push };
}
