// Mirrors src/audio_telemetry/schemas.py (the API's JSON contract).

export type EnhancerName = "none" | "gtcrn" | "rnnoise" | "deepfilternet3" | "auto";

export interface RoutingInfo {
  requested: "auto";
  chosen: EnhancerName;
  reason: string;
  predicted_delta_wer_pp?: Record<string, number>;
  path?: string[];
  router?: string;
}
export type Gender = "male" | "female" | "unknown";

export interface CodecInfo {
  container: string;
  codec: string;
  sample_rate: number;
  channels: number;
  bit_depth: number | null;
  bitrate_kbps: number | null;
  duration_s: number | null;
  detection_method: string;
  confidence: number;
  is_headerless: boolean;
  sample_rate_assumed: boolean;
  notes: string[];
  badge: string;
}

export interface DNSMOS {
  sig: number;
  bak: number;
  ovrl: number;
  windows: number;
}

export interface QualityReport {
  duration_s: number;
  sample_rate: number;
  peak_dbfs: number;
  rms_dbfs: number;
  crest_factor_db: number;
  dc_offset: number;
  noise_floor_dbfs: number;
  snr_db: number | null;
  effective_bandwidth_hz: number;
  clipping: {
    peak_abs: number;
    clipped_samples: number;
    clip_ratio: number;
    clipped_runs: number;
    longest_run: number;
    is_clipped: boolean;
  };
  silence: {
    threshold_dbfs: number;
    silence_ratio: number;
    active_ratio: number;
    longest_silence_s: number;
    is_digital_silence: boolean;
  };
  reverb: { rt60_s: number | null; decay_segments: number; confidence: string };
  dnsmos: DNSMOS | null;
}

export interface QualityDelta {
  snr_db: number | null;
  dnsmos_ovrl: number | null;
  dnsmos_sig: number | null;
  dnsmos_bak: number | null;
  noise_floor_db: number | null;
  active_ratio: number | null;
}

export interface SpeechSegment {
  start_s: number;
  end_s: number;
}

export interface SpeakerTurn extends SpeechSegment {
  speaker: string;
}

export interface SpeakerProfile {
  speaker: string;
  speech_s: number;
  f0_median_hz: number | null;
  f0_iqr_hz: number | null;
  voiced_ratio: number;
  gender: Gender;
  gender_confidence: number;
  gender_method: string;
  speaking_rate_sps: number | null;
}

export interface StageTiming {
  stage: string;
  ms: number;
  setup_ms: number;
  skipped: boolean;
}

export interface PipelineTelemetry {
  stages: StageTiming[];
  total_ms: number;
  setup_ms: number;
  audio_duration_s: number;
  rtf: number | null;
}

export interface PipelineConfig {
  enhancer: EnhancerName;
  /** Dry/wet: output = mix·enhanced + (1−mix)·raw. */
  enhancer_mix: number;
  vad: boolean;
  vad_threshold: number;
  diarization: boolean;
  diarizer: string;
  num_speakers: number | null;
  profiling: boolean;
  dnsmos: boolean;
  working_sample_rate: 8000 | 16000;
}

export interface PipelineReport {
  config: PipelineConfig;
  codec: CodecInfo;
  quality_pre: QualityReport;
  quality_post: QualityReport | null;
  quality_delta: QualityDelta | null;
  enhancement: {
    backend: EnhancerName;
    sample_rate: number;
    algorithmic_latency_ms: number;
    processing_ms: number;
    rtf: number;
    notes: string[];
    mix?: number;
    routing?: RoutingInfo | null;
  } | null;
  vad: {
    segments: SpeechSegment[];
    speech_s: number;
    speech_ratio: number;
    probabilities: number[];
    frame_hop_s: number;
  } | null;
  diarization: {
    backend: string;
    num_speakers: number;
    turns: SpeakerTurn[];
    notes: string[];
  } | null;
  speakers: SpeakerProfile[];
  telemetry: PipelineTelemetry;
}

/** End-of-session summary from the WebSocket (stored as a "stream" job). */
export interface StreamSummary {
  type: "summary";
  session_id: string;
  enhancer: EnhancerName;
  sample_rate: number;
  encoding: string;
  algorithmic_latency_ms: number;
  duration_s: number;
  processing_ms: number;
  rtf: number;
  enhancer_mix?: number;
  enhancer_switches: { t_s: number; enhancer: string; enhancer_mix?: number }[];
  vad?: { segments: SpeechSegment[]; speech_s: number; speech_ratio: number };
  quality_pre?: QualityReport;
  quality_post?: QualityReport;
  quality_delta?: QualityDelta;
  note?: string;
  job_id?: string;
  post_analysis_ms?: number;
  diarization?: PipelineReport["diarization"];
  speakers?: SpeakerProfile[];
}

export interface JobResponse<R = PipelineReport | StreamSummary> {
  job_id: string;
  kind?: "batch" | "stream";
  report: R;
  links: Record<string, string>;
}

export interface MelPayload {
  frames: number;
  n_mels: number;
  hop_s: number;
  db_range: [number, number];
  data: string; // base64 uint8, row-major frames × n_mels
}

export interface Visuals {
  duration_s: number;
  waveform: Record<string, { width: number; samples_per_px: number; min: number[]; max: number[] }>;
  mel: Record<string, MelPayload>;
  vad: SpeechSegment[];
  diarization: SpeakerTurn[];
  speakers: SpeakerProfile[];
}

export interface EnhancerCapability {
  available: boolean;
  reason: string;
  sample_rate: number;
  algorithmic_latency_ms: number;
  streaming: boolean;
}

export interface Capabilities {
  version: string;
  export_presets: string[];
  enhancers: Record<string, EnhancerCapability>;
  diarizers: Record<string, { available: boolean; reason: string }>;
  diarizer_auto: string;
  gender_probe: boolean;
  router?: { available: boolean; name?: string; features?: string[]; margin_pp?: number; meta?: Record<string, unknown> };
  models: Record<string, boolean>;
  limits: Record<string, number | string>;
}

// ---- WebSocket messages -----------------------------------------------------------

export interface LevelStats {
  rms_dbfs: number;
  noise_floor_dbfs: number;
  snr_db: number | null;
  peak_dbfs?: number;
  clipped_samples?: number;
}

export interface TelemetryMsg {
  type: "telemetry";
  t_s: number;
  input: LevelStats;
  output: LevelStats;
  vad?: { prob: number | null; max_prob: number | null; in_speech: boolean; speech_ratio: number };
  latency: {
    algorithmic_ms: number;
    buffered_ms: number;
    stages_ms: Record<string, number>;
    processing_ms: number;
    rtf: number;
  };
  mel_in?: MelPayload;
  mel_out?: MelPayload;
}

export interface ReadyMsg {
  type: "ready" | "config_ack";
  session_id: string;
  enhancer: EnhancerName;
  enhancer_sample_rate: number;
  enhancer_mix?: number;
  algorithmic_latency_ms: number;
  resampler_latency_ms?: number;
  vad: boolean;
  sample_rate: number;
  encoding: string;
  t_s?: number;
}

export type ServerMsg =
  | TelemetryMsg
  | ReadyMsg
  | { type: "vad"; event: "speech_start" | "speech_end"; t_s: number }
  | StreamSummary
  | { type: "error"; message: string }
  | { type: "status"; message: string }
  | { type: "pong" };

export function isPipelineReport(r: PipelineReport | StreamSummary): r is PipelineReport {
  return (r as PipelineReport).codec !== undefined;
}
