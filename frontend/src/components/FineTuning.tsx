import { useCallback, useEffect, useRef, useState } from "react";
import type { FinetunePhase } from "../features/navigation";
import { Sparkles } from "lucide-react";
import { BaseModels } from "./BaseModels";
import { Bakeoff } from "./Bakeoff";
import { QaDataset } from "./QaDataset";
import { LoraTraining } from "./LoraTraining";
import { EvaluateRelease } from "./EvaluateRelease";
import type { BakeoffJob, BaseModelJob, ImportJob } from "../types/baseModelJobs";
import { isActive, listJobs, progressFraction } from "../services/baseModelJobs";

type Phase = "A" | FinetunePhase;
const PHASES: { id: Phase; name: string; hint: string; done?: boolean }[] = [
  { id: "A", name: "GPU runtime", hint: "Ready", done: true },
  { id: "B", name: "Base models", hint: "Import a model" },
  { id: "C", name: "Zero-shot test", hint: "Answers before training" },
  { id: "D", name: "Q&A dataset", hint: "Review examples" },
  { id: "E", name: "LoRA training", hint: "Train an adapter" },
  { id: "F", name: "Evaluate & release", hint: "Compare and package" },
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

/** Step 15: fine-tune a pretrained open-weight base. One phase is shown at a time; the others keep running. */
export function FineTuning({ phase, onPhase }: { phase: FinetunePhase; onPhase: (phase: FinetunePhase) => void }) {
  const { jobs, refresh, error, modelsVersion, runsVersion, latestRun, bumpModels } = useJobs();
  const imports = jobs.filter((j): j is ImportJob => j.kind === "import");
  const bakeoffs = jobs.filter((j): j is BakeoffJob => j.kind === "bakeoff" && !j.request.finalTestId);
  const evaluationJobs = jobs.filter((j) => j.kind === "ask" || j.kind === "release" || j.kind === "release-verify" || (j.kind === "bakeoff" && !!j.request.finalTestId));
  const importing = imports.find(isActive);
  const busy: Partial<Record<Phase, string>> = {
    B: importing ? (importing.status === "queued" ? "Import queued" : `Importing ${Math.round((progressFraction(importing.progress) ?? 0) * 100)}%`) : undefined,
    C: bakeoffs.some(isActive) ? "Bake-off running" : undefined,
    F: evaluationJobs.some(isActive) ? "Job running" : undefined,
  };
  const order = PHASES.filter((p) => !p.done);
  const next = order[order.findIndex((p) => p.id === phase) + 1];
  const show = (id: Phase) => ({ hidden: phase !== id });
  return <div className="training-page">
    <section className="card training-form finetune-header">
      <span className="eyebrow">FINE-TUNE A PRETRAINED BASE · SHARED BY ALL PROJECTS</span>
      <nav className="finetune-phases" aria-label="Fine-tuning phases" role="tablist">
        {PHASES.map((p) => <button key={p.id} type="button" role="tab" aria-selected={phase === p.id} disabled={p.done}
          className={`finetune-phase${p.done ? " done" : ""}${phase === p.id ? " current" : ""}${busy[p.id] ? " busy" : ""}`}
          onClick={() => { if (p.id !== "A") onPhase(p.id); }} title={p.done ? "Done. GPU details are on the Environment page." : undefined}>
          <strong>{p.id}</strong><span>{p.name}</span><small>{busy[p.id] ?? p.hint}</small>
        </button>)}
      </nav>
    </section>
    {error && <p className="error-banner" role="alert">{error}</p>}
    <div {...show("B")}><BaseModels jobs={imports} version={modelsVersion} onJobsChanged={() => void refresh()} onModelsChanged={bumpModels}/></div>
    <div {...show("C")}><Bakeoff jobs={bakeoffs} runsVersion={runsVersion} modelsVersion={modelsVersion} latestRun={latestRun} onJobsChanged={() => void refresh()}/></div>
    <div {...show("D")}><QaDataset modelsVersion={modelsVersion}/></div>
    <div {...show("E")}><LoraTraining modelsVersion={modelsVersion}/></div>
    <div {...show("F")}><EvaluateRelease jobs={evaluationJobs} modelsVersion={modelsVersion} runsVersion={runsVersion} onJobsChanged={() => void refresh()}/></div>
    <div className="finetune-footer">
      {next && <button type="button" className="secondary" onClick={() => { if (next.id !== "A") onPhase(next.id); window.scrollTo({ top: 0, behavior: "smooth" }); }}>Next: {next.id} · {next.name} →</button>}
      <p className="dataset-caption"><Sparkles size={12}/> Models, datasets, runs and releases are shared by all projects. Jobs keep running when you switch phase or leave this page.</p>
    </div>
  </div>;
}
