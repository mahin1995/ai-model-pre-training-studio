import { useEffect, useState } from "react";
import type { Project } from "../types/project";
import { Playground } from "./Playground";
import { Evaluation } from "./Evaluation";

type Tab = "ask" | "scores";
const TAB_KEY = "studio.testModel.tab";
const TABS: { id: Tab; name: string; hint: string }[] = [
  { id: "ask", name: "Ask the model", hint: "Type a prompt and read the completion" },
  { id: "scores", name: "Score checkpoints", hint: "Fixed prompts, held-out text and reviews" },
];

/** Playground and Evaluation on one page. Both stay mounted so switching tabs keeps unsaved work. */
export function TestModel({ project, onSetup, onTraining, onDirtyChange }: {
  project: Project | null; onSetup: () => void; onTraining: () => void; onDirtyChange: (dirty: boolean) => void;
}) {
  const [tab, setTab] = useState<Tab>(() => (localStorage.getItem(TAB_KEY) === "scores" ? "scores" : "ask"));
  useEffect(() => { localStorage.setItem(TAB_KEY, tab); }, [tab]);
  if (!project?.revision) return <section className="empty-card"><h2>Save a project first.</h2><button className="primary" onClick={onSetup}>Project setup</button></section>;
  return <div className="training-page">
    <nav className="finetune-phases test-model-tabs" aria-label="Test model" role="tablist">
      {TABS.map((t) => <button key={t.id} type="button" role="tab" aria-selected={tab === t.id}
        className={`finetune-phase${tab === t.id ? " current" : ""}`} onClick={() => setTab(t.id)}>
        <span>{t.name}</span><small>{t.hint}</small>
      </button>)}
    </nav>
    <div hidden={tab !== "ask"}><Playground project={project} onSetup={onSetup} onTraining={onTraining}/></div>
    <div hidden={tab !== "scores"}><Evaluation project={project} onSetup={onSetup} onTraining={onTraining} onDirtyChange={onDirtyChange}/></div>
  </div>;
}
