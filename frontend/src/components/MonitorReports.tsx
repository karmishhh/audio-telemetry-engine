import { useEffect, useState } from "react";
import { api } from "../lib/api";
import { fmt } from "../lib/audio";
import type { MonitorReports as Reports } from "../lib/monitor";
import type { JobResponse } from "../lib/types";
import { JobView } from "./JobView";
import { Button, Card, Pill } from "./ui";

export function MonitorReports({ presets, publishing }: { presets: string[]; publishing: string }) {
  const [{ processing, reports }, setList] = useState<Reports>({ processing: [], reports: [] });
  const [id, setId] = useState("");
  const [job, setJob] = useState<JobResponse | null>(null);
  const [error, setError] = useState("");
  const [offline, setOffline] = useState(false);

  useEffect(() => {
    let stopped = false;
    let timer: ReturnType<typeof setTimeout>;
    async function refresh() {
      let delay = 2500;
      try {
        const list = await api.monitorReports();
        if (stopped) return;
        if (!list.processing.length) delay = 30_000;
        setOffline(false);
        setList(list);
        setId((key) => (list.reports.some((r) => r.job_id === key) ? key : ""));
      } catch {
        if (!stopped) setOffline(true);
      }
      if (!stopped) timer = setTimeout(refresh, delay);
    }
    void refresh();
    return () => {
      stopped = true;
      clearTimeout(timer);
    };
  }, [publishing]);

  useEffect(() => {
    let cancelled = false;
    setJob(null);
    setError("");
    if (id)
      api.job(id).then(
        (value) => {
          if (!cancelled) setJob(value);
        },
        (e) => {
          if (!cancelled) setError(e.message);
        },
      );
    return () => {
      cancelled = true;
    };
  }, [id]);

  async function remove(key: string) {
    if (!window.confirm("Delete this recording and report for all viewers?")) return;
    try {
      await api.deleteJob(key);
      if (id === key) setId("");
      setList((list) => ({ ...list, reports: list.reports.filter((r) => r.job_id !== key) }));
    } catch (e) {
      setError((e as Error).message);
    }
  }

  if (offline) return <p className="text-sm text-amber-300">Session reports unavailable. Retrying…</p>;
  if (!processing.length && !reports.length) return null;
  return (
    <div className="space-y-4">
      <Card title="Session reports" right={<Pill tone="warn">Shared recordings</Pill>}>
        <div className="max-h-60 divide-y divide-zinc-800 overflow-y-auto">
          {processing.map((r) => (
            <div key={r.session_id} className="py-2 text-sm text-cyan-200">
              {r.source} / {r.track} · Analysing…
            </div>
          ))}
          {reports.map((r) => (
            <div key={r.job_id} className="flex flex-wrap items-center gap-3 py-2">
              <span className="break-all font-mono text-sm text-zinc-200">
                {r.source} / {r.track}
              </span>
              <span className="text-xs text-zinc-400">
                {new Date(1000 * r.created).toLocaleString()} · {fmt.time(r.duration_s)}
              </span>
              {r.truncated && <Pill tone="warn">Recording limit reached</Pill>}
              <div className="ml-auto flex items-center gap-2">
                <Button
                  onClick={() => setId(id === r.job_id ? "" : r.job_id)}
                  variant={id === r.job_id ? "primary" : "default"}
                >
                  {id === r.job_id ? "Close report" : "View report"}
                </Button>
                <Button variant="ghost" onClick={() => void remove(r.job_id)}>
                  Delete
                </Button>
              </div>
            </div>
          ))}
        </div>
        {error && (
          <p role="alert" className="text-sm text-rose-400">
            {error}
          </p>
        )}
      </Card>
      {id && job?.job_id === id && <JobView key={id} jobId={id} report={job.report} presets={presets} />}
    </div>
  );
}
