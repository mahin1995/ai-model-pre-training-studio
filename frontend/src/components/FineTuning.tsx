import { useCallback, useEffect, useRef, useState } from "react";
import { Sparkles } from "lucide-react";
import { BaseModels } from "./BaseModels";
import { Bakeoff } from "./Bakeoff";
import { QaDataset } from "./QaDataset";
import type { BakeoffJob, BaseModelJob, ImportJob } from "../types/baseModelJobs";
import { isActive, listJobs } from "../services/baseModelJobs";

const PHASES: [string, string, "done" | "current" | "next", string?][] = [
  ["A", "GPU runtime", "done"],
  ["B", "Import base models", "current"],
  ["C", "Zero-shot bake-off", "current"],
  ["D", "Reviewed Q&A dataset", "current"],
  ["E", "LoRA training", "next"],
  ["F", "Evaluate and release", "next"],
];

/** Polls import and bake-off jobs: every 2 s while one is active, otherwise every 20 s. */
function useJobs() {
  const [jobs, setJobs] = useState<BaseModelJob[]>([]);
  const [modelsVersion, setModelsVersion] = useState(0);
  const [runsVersion, setRunsVersion] = useState(0);
  const [latestRun, setLatestRun] = useState("");
  const [error, setError] = useState("");
  const seen = useRef<Map<string, string> | null>(null);
  const refresh = useCallback(async () => {
    try {
      const all = await listJobs();
      setError("");
      const before = seen.current;
      if (before) {
        const finished = all.filter((j) => j.status === "completed" && before.has(j.id) && before.get(j.id) !== "completed");
        if (finished.some((j) => j.kind === "import")) setModelsVersion((n) => n + 1);
        const run = finished.find((j): j is BakeoffJob => j.kind === "bakeoff");
        if (run) { setRunsVersion((n) => n + 1); if (run.result?.runId) setLatestRun(run.result.runId); }
      }
      seen.current = new Map(all.map((j) => [j.id, j.status]));
      setJobs(all);
    } catch (e) { setError(e instanceof Error ? e.message : "Could not load jobs."); }
  }, []);
  const active = jobs.some(isActive);
  useEffect(() => {
    void refresh();
    const timer = window.setInterval(() => void refresh(), active ? 2000 : 20000);
    return () => window.clearInterval(timer);
  }, [refresh, active]);
  return { jobs, refresh, error, modelsVersion, runsVersion, latestRun, bumpModels: () => setModelsVersion((n) => n + 1) };
}

/** Step 15: fine-tune a pretrained open-weight base instead of a scratch checkpoint. */
export function FineTuning() {
  const { jobs, refresh, error, modelsVersion, runsVersion, latestRun, bumpModels } = useJobs();
  const imports = jobs.filter((j): j is ImportJob => j.kind === "import");
  const bakeoffs = jobs.filter((j): j is BakeoffJob => j.kind === "bakeoff");
  const importing = imports.some(isActive);
  return <div className="training-page">
    <section className="card training-form">
      <span className="eyebrow">STEP 15 · FINE-TUNE A PRETRAINED BASE</span>
      <h2>Start from a model that already reads Bangla.</h2>
      <p>The scratch model could not produce usable text, so fine-tuning starts from a small open-weight instruction model. First check how each base answers without training; fine-tune only if none meets the thresholds.</p>
      <ol className="finetune-phases" aria-label="Fine-tuning phases">
        {PHASES.map(([letter, name, state, note]) => <li key={letter} className={`finetune-phase ${state}`}><strong>{letter}</strong><span>{name}</span><small>{letter === "B" && importing ? "Importing" : note ?? (state === "done" ? "Done" : state === "current" ? "Now" : "Later")}</small></li>)}
      </ol>
    </section>
    {error && <p className="error-banner" role="alert">{error}</p>}
    <BaseModels jobs={imports} version={modelsVersion} onJobsChanged={() => void refresh()} onModelsChanged={bumpModels}/>
    <Bakeoff jobs={bakeoffs} runsVersion={runsVersion} modelsVersion={modelsVersion} latestRun={latestRun} onJobsChanged={() => void refresh()}/>
    <QaDataset modelsVersion={modelsVersion}/>
    <p className="dataset-caption"><Sparkles size={12}/> Base models, bake-off runs and the Q&A dataset are shared by all projects in this workspace. Jobs keep running if you leave this page.</p>
  </div>;
}
