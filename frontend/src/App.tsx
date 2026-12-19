import { useEffect, useState } from "react";
import { FilePanel } from "./components/FilePanel";
import { MonitorPanel } from "./components/MonitorPanel";
import { LivePanel } from "./components/LivePanel";
import { Card, Pill, Segmented, Select, Toggle } from "./components/ui";
import { api } from "./lib/api";
import { ENHANCER_LABELS } from "./lib/audio";
import type { Capabilities, EnhancerName, PipelineConfig } from "./lib/types";

type Mode = "file" | "live" | "monitor";

export default function App() {
  const [mode, setMode] = useState<Mode>("file");
  const [caps, setCaps] = useState<Capabilities | null>(null);
  const [ready, setReady] = useState<boolean | null>(null);
  const [enhancer, setEnhancer] = useState<EnhancerName>("gtcrn");
  const [mix, setMix] = useState(1);
  const [vad, setVad] = useState(true);
  const [diarization, setDiarization] = useState(true);
  const [profiling, setProfiling] = useState(true);
  const [dnsmos, setDnsmos] = useState(true);
  const [speakers, setSpeakers] = useState("auto");

  useEffect(() => {
    let stop = false;
    const poll = async () => {
      const ok = await api.ready();
      if (stop) return;
      setReady(ok);
      if (ok && !caps) api.capabilities().then(setCaps).catch(() => {});
      setTimeout(poll, ok ? 15_000 : 1_500);
    };
    void poll();
    return () => {
      stop = true;
    };
  }, [caps]);

  // live mode can only use streaming-capable enhancers
  useEffect(() => {
    if (mode === "live" && caps && enhancer !== "none" && !caps.enhancers[enhancer]?.streaming) setEnhancer("rnnoise");
  }, [mode, caps, enhancer]);

  const config: Partial<PipelineConfig> = {
    enhancer,
    enhancer_mix: mix,
    vad,
    diarization,
    profiling,
    dnsmos,
    num_speakers: speakers === "auto" ? null : Number(speakers),
  };
  const presets = caps?.export_presets ?? ["wav_16k_pcm16"];

  return (
    <div className="min-h-screen">
      <header className="sticky top-0 z-30 border-b border-zinc-800/80 bg-zinc-950/85 backdrop-blur">
        <div className="mx-auto flex max-w-[1600px] flex-wrap items-center gap-4 px-5 py-3">
          <div className="flex items-center gap-2.5">
            <img src="/favicon.svg" alt="" className="h-7 w-7" />
            <div>
              <h1 className="text-[15px] font-semibold tracking-tight text-zinc-100">Audio Telemetry Studio</h1>
              <p className="text-[11px] text-zinc-500">pre-ASR conditioning · quality telemetry</p>
            </div>
          </div>
          <nav className="ml-6 inline-flex rounded-lg border border-zinc-800 bg-zinc-900 p-0.5">
            {(["file", "live", "monitor"] as const).map((m) => (
              <button
                key={m}
                onClick={() => setMode(m)}
                className={`rounded-md px-3.5 py-1.5 text-sm transition ${
                  mode === m ? "bg-zinc-700 text-zinc-50" : "text-zinc-400 hover:text-zinc-200"
                }`}
              >
                {m === "file" ? "📁 File upload" : m === "live" ? "🎙️ Live stream" : "Monitor"}
              </button>
            ))}
          </nav>
          <div className="ml-auto flex items-center gap-2">
            {caps && <span className="hidden font-mono text-xs text-zinc-500 md:inline">v{caps.version}</span>}
            <Pill tone={ready ? "good" : ready === false ? "warn" : "default"}>
              <span className={`h-1.5 w-1.5 rounded-full ${ready ? "bg-emerald-400" : "bg-amber-400 animate-pulse"}`} />
              {ready ? "engine ready" : ready === false ? "warming / offline" : "connecting"}
            </Pill>
          </div>
        </div>
      </header>

      <div className="mx-auto grid max-w-[1600px] gap-5 px-5 py-5 lg:grid-cols-[280px_1fr]">
        <aside className="space-y-4 lg:sticky lg:top-[72px] lg:self-start">
          {mode === "monitor" && (
            <Card title="HTTP input">
              <div className="space-y-3 text-xs leading-relaxed text-zinc-400">
                <code className="text-cyan-300">POST /v1/ingest</code>
                <p>Publish one mono audio/L16 stream per track. Use the source name to group related tracks.</p>
                <p>Everyone with access to this server can see these levels and spectrograms. No recordings are kept.</p>
                <p>Time shows the audio received plus the sender’s starting offset. Clipped samples accumulate per upload.</p>
              </div>
            </Card>
          )}
          <Card title="Pipeline" className={mode === "monitor" ? "hidden" : ""}>
            <div className="space-y-3">
              <Select
                label="Speech enhancement backend"
                value={enhancer}
                onChange={(v) => setEnhancer(v as EnhancerName)}
                options={[
                  {
                    value: "auto",
                    label: `${ENHANCER_LABELS.auto}${mode === "live" ? " (batch only)" : ""}${
                      caps?.router && !caps.router.available ? " (not trained)" : ""
                    }`,
                    disabled: mode === "live" || (caps?.router ? !caps.router.available : false),
                    title: "Picks the front-end (or none) that minimises predicted Whisper WER",
                  },
                  { value: "none", label: ENHANCER_LABELS.none },
                  ...Object.entries(caps?.enhancers ?? { gtcrn: null, rnnoise: null, deepfilternet3: null }).map(
                    ([k, c]) => ({
                      value: k,
                      label: `${ENHANCER_LABELS[k] ?? k}${c && !c.available ? " (unavailable)" : ""}${
                        mode === "live" && c && !c.streaming ? " (offline only)" : ""
                      }`,
                      disabled: !!c && (!c.available || (mode === "live" && !c.streaming)),
                      title: c?.reason,
                    }),
                  ),
                ]}
              />
              {enhancer === "auto" && caps?.router?.available && (
                <p className="font-mono text-[11px] text-zinc-500">
                  {caps.router.name} · enhances only if predicted ΔWER ≤ −{caps.router.margin_pp} pp
                </p>
              )}
              {enhancer !== "none" && (
                <Segmented
                  label="Dry / wet mix"
                  value={mix}
                  onChange={setMix}
                  options={[
                    { value: 0.25, label: "25%", title: "25% enhanced + 75% raw" },
                    { value: 0.5, label: "50%", title: "50% enhanced + 50% raw" },
                    { value: 1, label: "100%", title: "fully enhanced" },
                  ]}
                  note={
                    mix < 1
                      ? `blending raw back in avoids most or all of the WER penalty (safest at 25%)${mode === "live" ? " · switches live" : ""}`
                      : `best for listening; raises Whisper WER${mode === "live" ? " · switches live" : ""}`
                  }
                />
              )}
              {caps?.enhancers[enhancer] && (
                <p className="font-mono text-[11px] text-zinc-500">
                  native {caps.enhancers[enhancer].sample_rate / 1000} kHz · alg. latency{" "}
                  {caps.enhancers[enhancer].algorithmic_latency_ms} ms
                  {caps.enhancers[enhancer].streaming ? " · streaming" : " · offline"}
                </p>
              )}
              <div className="divide-y divide-zinc-800/80">
                <Toggle
                  label="Voice activity detection"
                  checked={vad}
                  onChange={setVad}
                  note={mode === "live" ? "live · speech lamp + events" : undefined}
                />
                <Toggle
                  label="Speaker diarization"
                  checked={diarization}
                  onChange={setDiarization}
                  hint={`backend: ${caps?.diarizer_auto ?? "auto"}`}
                  note={mode === "live" ? "on the recording, after Stop" : undefined}
                />
                <Toggle
                  label="Gender & speaking rate"
                  checked={profiling}
                  onChange={setProfiling}
                  hint={caps?.gender_probe ? "TitaNet probe + F0" : "F0 only"}
                  note={mode === "live" ? "on the recording, after Stop" : undefined}
                />
                <Toggle
                  label="DNSMOS quality scoring"
                  checked={dnsmos}
                  onChange={setDnsmos}
                  note={mode === "live" ? "session report, after Stop" : undefined}
                />
              </div>
              {mode === "live" && (
                <p className="text-[11px] leading-snug text-zinc-500">
                  Live mode runs enhancement, VAD and telemetry in real time. Whole-recording analyses run once
                  when you press Stop and appear in the session report.
                </p>
              )}
              {diarization && (
                <Select
                  label="Speakers"
                  value={speakers}
                  onChange={setSpeakers}
                  options={[{ value: "auto", label: "Estimate automatically" }, ...[1, 2, 3, 4, 5, 6].map((n) => ({ value: String(n), label: `${n} known` }))]}
                />
              )}
            </div>
          </Card>
          {caps && mode !== "monitor" && (
            <Card title="Engine">
              <dl className="grid grid-cols-2 gap-y-1 font-mono text-xs">
                <dt className="text-zinc-500">diarizer</dt>
                <dd className="text-right text-zinc-300">{caps.diarizer_auto}</dd>
                <dt className="text-zinc-500">gender probe</dt>
                <dd className="text-right text-zinc-300">{caps.gender_probe ? "TitaNet" : "F0 only"}</dd>
                <dt className="text-zinc-500">DNSMOS</dt>
                <dd className="text-right text-zinc-300">{caps.models.dnsmos ? "loaded" : "missing"}</dd>
                <dt className="text-zinc-500">batch</dt>
                <dd className="text-right text-zinc-300">
                  {String(caps.limits.batch_executor)} × {String(caps.limits.batch_workers)}
                </dd>
                <dt className="text-zinc-500">streams</dt>
                <dd className="text-right text-zinc-300">
                  {String(caps.limits.active_streams)}/{String(caps.limits.max_streams)}
                </dd>
              </dl>
            </Card>
          )}
        </aside>

        <main className="min-w-0">
          {/* keep both mounted so a running live session survives tab switches */}
          <div hidden={mode !== "file"}>
            <FilePanel config={config} presets={presets} />
          </div>
          <div hidden={mode !== "live"}>
            <LivePanel
              caps={caps}
              enhancer={enhancer}
              setEnhancer={setEnhancer}
              mix={mix}
              vad={vad}
              post={{ diarization, profiling, dnsmos, num_speakers: config.num_speakers ?? null }}
              presets={presets}
            />
          </div>
          {mode === "monitor" && <MonitorPanel />}
        </main>
      </div>
    </div>
  );
}
