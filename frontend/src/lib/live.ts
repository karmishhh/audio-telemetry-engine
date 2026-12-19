import { api } from "./api";
import { floatToS16, s16ToFloat } from "./audio";
import type { EnhancerName, ReadyMsg, ServerMsg, StreamSummary } from "./types";

export type LiveSource = { kind: "mic" } | { kind: "file"; file: File };
export type Monitor = "enhanced" | "raw" | "off";

export interface PlayoutStats {
  bufferedMs: number;
  underruns: number;
  skips: number; // latency-cap catch-ups after a burst
}

export interface LiveCallbacks {
  onMessage: (msg: ServerMsg) => void;
  onRtt: (ms: number) => void;
  onPlayout: (stats: PlayoutStats) => void;
  onEnded?: () => void; // file source finished playing
}

export interface LiveStartOptions {
  source: LiveSource;
  enhancer: EnhancerName;
  /** Dry/wet mix (wet fraction), switchable live. */
  enhancerMix?: number;
  vad: boolean;
  monitor: Monitor;
  chunkMs?: number;
  telemetryIntervalMs?: number;
  /** Whole-recording analyses run once after stop. */
  post?: PostSessionOptions;
}

export interface PostSessionOptions {
  diarization: boolean;
  profiling: boolean;
  dnsmos: boolean;
  num_speakers: number | null;
}

/**
 * Browser side of `/v1/stream`: capture (mic or a decoded file) → AudioWorklet → 20 ms
 * PCM16 chunks → WebSocket; enhanced audio back → jitter-buffered AudioWorklet player.
 *
 * Browser DSP (echo cancellation, noise suppression, AGC) is disabled so the server's
 * enhancer is the only thing touching the signal.
 */
export class LiveSession {
  private ctx?: AudioContext;
  private ws?: WebSocket;
  private capture?: AudioWorkletNode;
  private player?: AudioWorkletNode;
  private rawGain?: GainNode;
  private enhGain?: GainNode;
  private mediaStream?: MediaStream;
  private fileNode?: AudioBufferSourceNode;
  private sendTimes: number[] = [];
  private summaryWaiter?: (s: StreamSummary) => void;
  ready?: ReadyMsg;

  constructor(private cb: LiveCallbacks) {}

  get sampleRate(): number {
    return this.ctx?.sampleRate ?? 48_000;
  }

  async start(opts: LiveStartOptions): Promise<ReadyMsg> {
    const chunkMs = opts.chunkMs ?? 20;
    // 48 kHz matches RNNoise/DFN natively (no server resampling). Firefox refuses to mix
    // rates between a mic and a context, so fall back to the device rate there.
    this.ctx = await this.createContext(opts.source.kind === "mic");
    const ctx = this.ctx;
    await ctx.audioWorklet.addModule("/worklets/capture.js");
    await ctx.audioWorklet.addModule("/worklets/player.js");

    this.capture = new AudioWorkletNode(ctx, "ate-capture", {
      processorOptions: { chunkSamples: Math.round((ctx.sampleRate * chunkMs) / 1000) },
    });
    this.player = new AudioWorkletNode(ctx, "ate-player", {
      outputChannelCount: [1],
      processorOptions: { prebufferMs: 30, maxMs: 100 },
    });
    this.rawGain = ctx.createGain();
    this.enhGain = ctx.createGain();
    const sink = ctx.createGain();
    sink.gain.value = 0; // keeps the capture node pulled by the graph, silently
    this.capture.connect(sink).connect(ctx.destination);
    this.player.connect(this.enhGain).connect(ctx.destination);
    this.rawGain.connect(ctx.destination);
    this.setMonitor(opts.monitor);
    this.player.port.onmessage = (e) => this.cb.onPlayout(e.data);

    const ready = await this.openSocket({
      type: "start",
      sample_rate: ctx.sampleRate,
      encoding: "pcm_s16le",
      enhancer: opts.enhancer,
      enhancer_mix: opts.enhancerMix ?? 1,
      vad: opts.vad,
      telemetry_interval_ms: opts.telemetryIntervalMs ?? 250,
      return_audio: true,
      mel: true,
      ...(opts.post ?? {}),
    });
    this.ready = ready;

    this.capture.port.onmessage = (e: MessageEvent<Float32Array>) => {
      if (this.ws?.readyState !== WebSocket.OPEN) return;
      this.sendTimes.push(performance.now());
      if (this.sendTimes.length > 64) this.sendTimes.shift();
      this.ws.send(floatToS16(e.data));
    };

    const src = await this.connectSource(opts.source);
    src.connect(this.capture);
    src.connect(this.rawGain);
    if (ctx.state === "suspended") await ctx.resume();
    return ready;
  }

  private async createContext(isMic: boolean): Promise<AudioContext> {
    try {
      const ctx = new AudioContext({ sampleRate: 48_000, latencyHint: "interactive" });
      if (isMic) {
        // probe: Firefox throws when the mic rate differs from the context rate
        const s = await navigator.mediaDevices.getUserMedia({ audio: micConstraints });
        try {
          ctx.createMediaStreamSource(s);
        } finally {
          s.getTracks().forEach((t) => t.stop());
        }
      }
      return ctx;
    } catch {
      return new AudioContext({ latencyHint: "interactive" });
    }
  }

  private async connectSource(source: LiveSource): Promise<AudioNode> {
    const ctx = this.ctx!;
    if (source.kind === "mic") {
      this.mediaStream = await navigator.mediaDevices.getUserMedia({ audio: micConstraints });
      return ctx.createMediaStreamSource(this.mediaStream);
    }
    const buf = await ctx.decodeAudioData(await source.file.arrayBuffer());
    const node = ctx.createBufferSource();
    node.buffer = buf;
    node.onended = () => this.cb.onEnded?.();
    node.start();
    this.fileNode = node;
    return node;
  }

  private openSocket(start: Record<string, unknown>): Promise<ReadyMsg> {
    return new Promise((resolve, reject) => {
      const ws = new WebSocket(api.streamUrl());
      ws.binaryType = "arraybuffer";
      this.ws = ws;
      let readySeen = false;
      ws.onopen = () => ws.send(JSON.stringify(start));
      ws.onerror = () => !readySeen && reject(new Error("WebSocket connection failed"));
      ws.onclose = (e) => {
        if (!readySeen) reject(new Error(e.reason || `socket closed (${e.code})`));
      };
      ws.onmessage = (e) => {
        if (e.data instanceof ArrayBuffer) {
          const last = this.sendTimes[this.sendTimes.length - 1];
          if (last !== undefined) this.cb.onRtt(performance.now() - last);
          this.player?.port.postMessage(s16ToFloat(e.data));
          return;
        }
        const msg = JSON.parse(e.data) as ServerMsg;
        if (msg.type === "ready") {
          readySeen = true;
          resolve(msg);
        } else if (msg.type === "error" && !readySeen) {
          reject(new Error(msg.message));
          return;
        } else if (msg.type === "summary") {
          this.summaryWaiter?.(msg);
        }
        this.cb.onMessage(msg);
      };
    });
  }

  setMonitor(m: Monitor): void {
    if (!this.rawGain || !this.enhGain) return;
    this.rawGain.gain.value = m === "raw" ? 1 : 0;
    this.enhGain.gain.value = m === "enhanced" ? 1 : 0;
  }

  switchEnhancer(enhancer: EnhancerName): void {
    this.ws?.send(JSON.stringify({ type: "config", enhancer }));
  }

  setMix(enhancer_mix: number): void {
    this.ws?.send(JSON.stringify({ type: "config", enhancer_mix }));
  }

  setVad(vad: boolean): void {
    this.ws?.send(JSON.stringify({ type: "config", vad }));
  }

  /** Stop capturing, flush the server, and resolve with the session summary. */
  async stop(): Promise<StreamSummary | undefined> {
    this.capture?.port.postMessage("stop");
    this.capture?.disconnect();
    try {
      this.fileNode?.stop();
    } catch {
      /* already ended */
    }
    this.mediaStream?.getTracks().forEach((t) => t.stop());
    let summary: StreamSummary | undefined;
    if (this.ws?.readyState === WebSocket.OPEN) {
      const wait = new Promise<StreamSummary>((res) => (this.summaryWaiter = res));
      this.ws.send(JSON.stringify({ type: "stop" }));
      // post-session diarization/profiling can take a few seconds on long recordings
      summary = await Promise.race([wait, new Promise<undefined>((r) => setTimeout(r, 120_000))]);
    }
    this.ws?.close();
    setTimeout(() => this.ctx?.close(), 400); // let the last enhanced audio play out
    return summary;
  }
}

const micConstraints: MediaTrackConstraints = {
  channelCount: 1,
  echoCancellation: false,
  noiseSuppression: false,
  autoGainControl: false,
};
