import { useRef, useState } from "react";
import { api } from "../lib/api";
import type { JobResponse, PipelineConfig, PipelineReport } from "../lib/types";
import { JobView } from "./JobView";
import { Button, Card, Select } from "./ui";

const ACCEPT = ".wav,.mp3,.flac,.ogg,.opus,.webm,.m4a,.aiff,.au,.ulaw,.mulaw,.alaw,.raw,.pcm,.sln,.sln16";
const HEADERLESS = /\.(raw|pcm|bin|s16|ulaw|mulaw|alaw|ul|al|sln\d*)$/i;

export function FilePanel({ config, presets }: { config: Partial<PipelineConfig>; presets: string[] }) {
  const input = useRef<HTMLInputElement>(null);
  const [file, setFile] = useState<File | null>(null);
  const [drag, setDrag] = useState(false);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [job, setJob] = useState<JobResponse<PipelineReport> | null>(null);
  const [hintCodec, setHintCodec] = useState("auto");
  const [hintRate, setHintRate] = useState("auto");
  const headerless = file ? HEADERLESS.test(file.name) : false;

  const run = async (f: File | null = file) => {
    if (!f) return;
    setBusy(true);
    setError(null);
    try {
      const hints =
        HEADERLESS.test(f.name) && (hintCodec !== "auto" || hintRate !== "auto")
          ? {
              codec: hintCodec !== "auto" ? hintCodec : undefined,
              sample_rate: hintRate !== "auto" ? Number(hintRate) : undefined,
            }
          : undefined;
      setJob(await api.process(f, config, hints));
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setBusy(false);
    }
  };

  const pick = (f: File | undefined) => {
    if (!f) return;
    setFile(f);
    setJob(null);
    if (!HEADERLESS.test(f.name)) void run(f);
  };

  return (
    <div className="space-y-4">
      <Card title="Batch file analysis">
        <div
          onDragOver={(e) => {
            e.preventDefault();
            setDrag(true);
          }}
          onDragLeave={() => setDrag(false)}
          onDrop={(e) => {
            e.preventDefault();
            setDrag(false);
            pick(e.dataTransfer.files[0]);
          }}
          onClick={() => input.current?.click()}
          className={`grid cursor-pointer place-items-center rounded-xl border-2 border-dashed px-6 py-10 text-center transition ${
            drag ? "border-cyan-400 bg-cyan-400/5" : "border-zinc-700 hover:border-zinc-500"
          }`}
        >
          <input
            ref={input}
            type="file"
            accept={ACCEPT}
            className="hidden"
            onChange={(e) => pick(e.target.files?.[0])}
          />
          <div className="text-3xl">🎙️</div>
          <p className="mt-2 text-sm text-zinc-300">
            {file ? (
              <span className="font-mono">{file.name}</span>
            ) : (
              <>Drop audio here or click to browse</>
            )}
          </p>
          <p className="mt-1 text-xs text-zinc-500">
            WAV · MP3 · FLAC · OGG/Opus · WebM · G.711 μ-law/A-law · raw PCM (headerless streams are auto-detected)
          </p>
        </div>

        {headerless && (
          <div className="mt-4 flex flex-wrap items-end gap-3 rounded-lg border border-amber-800/50 bg-amber-950/20 p-3">
            <p className="w-full text-xs text-amber-300/90">
              Headerless stream: the codec is detected from the content, but the sample rate cannot be. Override if
              you know them.
            </p>
            <div className="w-48">
              <Select
                label="Codec"
                value={hintCodec}
                onChange={setHintCodec}
                options={[
                  { value: "auto", label: "Auto-detect" },
                  { value: "pcm_mulaw", label: "G.711 μ-law" },
                  { value: "pcm_alaw", label: "G.711 A-law" },
                  { value: "pcm_s16le", label: "PCM S16LE" },
                  { value: "pcm_s16be", label: "PCM S16BE" },
                ]}
              />
            </div>
            <div className="w-36">
              <Select
                label="Sample rate"
                value={hintRate}
                onChange={setHintRate}
                options={[
                  { value: "auto", label: "Default" },
                  ...["8000", "16000", "24000", "48000"].map((r) => ({ value: r, label: `${r} Hz` })),
                ]}
              />
            </div>
            <Button variant="primary" onClick={() => run()} disabled={busy}>
              Analyse
            </Button>
          </div>
        )}

        <div className="mt-3 flex items-center gap-3">
          {file && !headerless && (
            <Button onClick={() => run()} disabled={busy}>
              ↻ Re-run with current settings
            </Button>
          )}
          {busy && (
            <span className="flex items-center gap-2 text-sm text-cyan-300">
              <span className="h-3 w-3 animate-spin rounded-full border-2 border-cyan-300 border-t-transparent" />
              decoding · diagnosing · enhancing · diarizing…
            </span>
          )}
          {error && <span className="text-sm text-rose-400">✕ {error}</span>}
        </div>
      </Card>

      {job && <JobView key={job.job_id} jobId={job.job_id} report={job.report} presets={presets} />}
    </div>
  );
}
