import { useCallback, useEffect, useMemo, useState } from "react";
import { Cpu } from "lucide-react";
import type { BaseModel } from "../types/baseModels";
import type { SftVersion } from "../types/sft";
import type { FinetuneMetrics, FinetuneRun, LoraConfig } from "../types/finetune";
import { listBaseModels } from "../services/baseModels";
import { listVersions } from "../services/sft";
import { formatBytes } from "../services/baseModelJobs";
import {
  DEFAULT_CONFIG, MAX_BASE_BYTES, cancelRun, configProblems, createRun, deleteRun, describeRunProgress, getMetrics,
  isRunActive, listRuns, resumeRun, totalSteps,
} from "../services/finetune";

const message = (e: unknown, fallback: string) => (e instanceof Error ? e.message : fallback);
const loss = (value: number | null | undefined) => (value === null || value === undefined ? "—" : value.toFixed(4));

/** Phase E: LoRA fine-tuning runs in the GPU queue, with checkpoints, cancel and resume. */
export function LoraTraining({ modelsVersion }: { modelsVersion: number }) {
  const [runs, setRuns] = useState<FinetuneRun[]>([]);
  const [models, setModels] = useState<BaseModel[]>([]);
  const [versions, setVersions] = useState<SftVersion[]>([]);
  const [selected, setSelected] = useState("");
  const [error, setError] = useState("");
  const refresh = useCallback(async (signal?: AbortSignal) => {
    try { setRuns(await listRuns(signal)); setError(""); }
    catch (e) { if (!signal?.aborted) setError(message(e, "Could not load fine-tuning runs.")); }
  }, []);
  useEffect(() => {
    const controller = new AbortController();
    void Promise.all([listBaseModels(controller.signal), listVersions(controller.signal)])
      .then(([m, v]) => { setModels(m); setVersions(v); })
      .catch((e: unknown) => { if (!controller.signal.aborted) setError(message(e, "Could not load base models or dataset versions.")); });
    return () => controller.abort();
  }, [modelsVersion]);
  const active = runs.some(isRunActive);
  useEffect(() => {
    const controller = new AbortController();
    void refresh(controller.signal);
    const timer = window.setInterval(() => void refresh(), active ? 2000 : 20000);
    return () => { controller.abort(); window.clearInterval(timer); };
  }, [refresh, active]);
  useEffect(() => { if (!selected && runs[0]) setSelected(runs[0].id); }, [runs, selected]);
  const current = runs.find((r) => r.id === selected);

  async function act(operation: () => Promise<unknown>, fallback: string) {
    setError("");
    try { await operation(); await refresh(); } catch (e) { setError(message(e, fallback)); }
  }

  return <section className="card training-runtime" aria-label="LoRA fine-tuning">
    <div className="card-heading"><div><span className="eyebrow">PHASE E · LORA FINE-TUNING</span><h2>Train a small adapter on the reviewed examples</h2></div><Cpu size={22}/></div>
    <p>The base model stays frozen; only low-rank adapter weights are trained, on the answer tokens only. Validation loss is measured every few steps and the best checkpoint is chosen by validation loss alone. Final-test examples are never used here.</p>
    {error && <p className="error-banner" role="alert">{error}</p>}
    <NewRun models={models} versions={versions} runs={runs} busy={active} onCreated={(r) => { setSelected(r.id); void refresh(); }} onError={setError}/>
    {runs.length > 0 && <div className="basejob-list">
      {runs.map((r) => <RunCard key={r.id} run={r} selected={r.id === selected} onSelect={() => setSelected(r.id)}
        onCancel={() => void act(() => cancelRun(r.id), "Could not cancel the run.")}
        onResume={() => void act(() => resumeRun(r.id), "Could not resume the run.")}
        onDelete={() => { if (window.confirm(`Delete run "${r.name}" and its checkpoints?`)) void act(() => deleteRun(r.id), "Could not delete the run."); }}/>)}
    </div>}
    {current && <RunDetails run={current}/>}
  </section>;
}

function NewRun({ models, versions, runs, busy, onCreated, onError }: {
  models: BaseModel[]; versions: SftVersion[]; runs: FinetuneRun[]; busy: boolean;
  onCreated: (run: FinetuneRun) => void; onError: (e: string) => void;
}) {
  const usable = models.filter((m) => m.licenseStatus === "confirmed" && m.totalBytes <= MAX_BASE_BYTES);
  const [name, setName] = useState("");
  const [baseId, setBaseId] = useState("");
  const [versionId, setVersionId] = useState("");
  const [start, setStart] = useState("");
  const [config, setConfig] = useState<LoraConfig>(DEFAULT_CONFIG);
  const [sending, setSending] = useState(false);
  const base = usable.find((m) => m.id === baseId) ?? usable[0];
  const version = versions.find((v) => v.id === versionId) ?? versions[0];
  const adapters = useMemo(() => runs.filter((r) => base && r.baseModelId === base.id)
    .flatMap((r) => r.checkpoints.filter((c) => c.validationLoss !== null).map((c) => ({ key: `${r.id}:${c.step}`, label: `${r.name} · step ${c.step} · validation ${loss(c.validationLoss)}${c.best ? " (best)" : ""}` }))), [runs, base]);
  const problems = configProblems(config, base?.architecture.maxPositionEmbeddings);
  const steps = version ? totalSteps(version.manifest.splits.train.examples, config) : 0;
  const set = <K extends keyof LoraConfig>(key: K, value: LoraConfig[K]) => setConfig((c) => ({ ...c, [key]: value }));
  const number = (key: keyof LoraConfig, label: string, step: number, min: number, max: number, hint?: string) =>
    <label>{label}<input type="number" step={step} min={min} max={max} value={config[key] as number}
      onChange={(e) => set(key, Number(e.target.value) as never)}/>{hint && <small>{hint}</small>}</label>;

  async function submit() {
    if (!base || !version) return;
    setSending(true); onError("");
    try {
      const [runId, step] = start ? start.split(":") : [];
      onCreated(await createRun({ name: name.trim() || `${base.repoId.split("/")[1]} · v${version.version}`, baseModelId: base.id,
        sftVersionId: version.id, config, initFrom: runId ? { runId, step: Number(step) } : null }));
      setName("");
    } catch (e) { onError(message(e, "Could not start the run.")); }
    finally { setSending(false); }
  }

  if (!usable.length || !versions.length) {
    return <p className="dataset-caption">Needs an imported base model with a confirmed license (up to about 2.5B parameters) and a published Q&A dataset version.{models.some((m) => m.totalBytes > MAX_BASE_BYTES) ? " Larger bases need QLoRA, which is not installed." : ""}</p>;
  }
  return <details className="sft-plan" open={!runs.length}>
    <summary><strong>Start a fine-tuning run</strong></summary>
    <div className="sft-row">
      <label>Run name<input value={name} maxLength={120} placeholder="Optional" onChange={(e) => setName(e.target.value)}/></label>
      <label>Base model<select value={base?.id} onChange={(e) => { setBaseId(e.target.value); setStart(""); }}>
        {usable.map((m) => <option key={m.id} value={m.id}>{m.repoId} ({formatBytes(m.totalBytes)})</option>)}</select></label>
      <label>Q&A dataset version<select value={version?.id} onChange={(e) => setVersionId(e.target.value)}>
        {versions.map((v) => <option key={v.id} value={v.id}>Version {v.version} · {v.manifest.splits.train.examples} train, {v.manifest.splits.validation.examples} validation</option>)}</select></label>
      <label>Start from<select value={start} onChange={(e) => setStart(e.target.value)}>
        <option value="">New adapter</option>{adapters.map((a) => <option key={a.key} value={a.key}>{a.label}</option>)}</select></label>
    </div>
    <div className="sft-row">
      <label>LoRA rank<select value={config.loraRank} onChange={(e) => { const r = Number(e.target.value) as LoraConfig["loraRank"]; setConfig((c) => ({ ...c, loraRank: r, loraAlpha: r * 2 })); }}>
        {[4, 8, 16, 32, 64].map((r) => <option key={r} value={r}>{r}</option>)}</select><small>16 is recommended</small></label>
      {number("loraAlpha", "LoRA alpha", 1, 1, 256, "Usually 2 × rank")}
      {number("loraDropout", "LoRA dropout", 0.01, 0, 0.3)}
      {number("learningRate", "Learning rate", 0.00001, 0.00001, 0.0005, "Recommended 0.0001–0.0002")}
      {number("warmupRatio", "Warmup share", 0.01, 0, 0.1, "3–5% of steps, then cosine decay")}
      {number("epochs", "Epochs", 1, 1, 5, "2–3 recommended")}
      {number("microBatch", "Micro-batch", 1, 1, 8, "Examples per forward pass")}
      {number("effectiveBatch", "Effective batch", 1, 1, 64, "Examples per optimizer step")}
      {number("maxSequence", "Max tokens per example", 128, 256, 4096, "Longer examples are refused, never cut")}
      {number("evalEvery", "Validate every N steps", 1, 1, 1000)}
      {number("samplePrompts", "Sample answers per validation", 1, 0, 5)}
      {number("seed", "Seed", 1, 0, 2147483647)}
      <label>Device<select value={config.device} onChange={(e) => set("device", e.target.value as LoraConfig["device"])}>
        <option value="auto">GPU if available</option><option value="cuda">GPU only</option><option value="cpu">CPU (very slow)</option></select></label>
      <label className="bakeoff-check"><input type="checkbox" checked={config.gradientCheckpointing} onChange={(e) => set("gradientCheckpointing", e.target.checked)}/>Gradient checkpointing (saves GPU memory)</label>
    </div>
    <p className="dataset-caption">{steps} optimizer steps ({version?.manifest.splits.train.examples} examples × {config.epochs} epochs ÷ {config.effectiveBatch} per step). Checkpoints keep the latest two and the best.</p>
    {problems.map((p) => <p key={p} className="sft-warnings">{p}</p>)}
    <div className="bakeoff-toolbar">
      <button className="primary" disabled={sending || busy || problems.length > 0} onClick={() => void submit()}>Start training</button>
      {busy && <span className="dataset-caption">A run is already queued or running.</span>}
      <button onClick={() => setConfig(DEFAULT_CONFIG)}>Reset to recommended</button>
    </div>
  </details>;
}

function RunCard({ run, selected, onSelect, onCancel, onResume, onDelete }: {
  run: FinetuneRun; selected: boolean; onSelect: () => void; onCancel: () => void; onResume: () => void; onDelete: () => void;
}) {
  const p = run.progress;
  return <div className={`basejob ${run.status}${selected ? " selected" : ""}`}>
    <div className="basejob-head"><strong>{run.name}</strong><span className="pill">{run.cancelRequested && run.status === "running" ? "stopping" : run.status}</span></div>
    <p className="dataset-caption">{run.lineage.baseModel.repoId} · dataset v{run.lineage.dataset.version} · rank {run.config.loraRank} · lr {run.config.learningRate} · {run.config.epochs} epochs{run.lineage.initAdapter ? ` · from step ${run.lineage.initAdapter.step}` : ""}{run.attempts > 1 ? ` · attempt ${run.attempts}` : ""}</p>
    {isRunActive(run) && p?.totalSteps ? <progress max={p.totalSteps} value={p.step ?? 0}/> : null}
    {p && run.status !== "completed" && <p>{describeRunProgress(p)}</p>}
    {run.result && <p>Best checkpoint: step {run.result.bestCheckpoint.step}, validation loss {loss(run.result.bestCheckpoint.validationLoss)} · reload check {run.result.reloadCheck.passed ? "passed" : "FAILED"} (max logit difference {run.result.reloadCheck.maxAbsDifference})</p>}
    {run.error && <p className="basejob-error">{run.error}</p>}
    <div className="training-actions">
      {!selected && <button onClick={onSelect}>Show details</button>}
      {isRunActive(run) && !run.cancelRequested && <button onClick={onCancel}>{run.status === "running" ? "Stop (saves a checkpoint)" : "Cancel"}</button>}
      {(run.status === "cancelled" || run.status === "failed") && <button className="primary" onClick={onResume}>Resume{run.checkpoints.length ? ` from step ${run.checkpoints.at(-1)?.step}` : ""}</button>}
      {!isRunActive(run) && <button onClick={onDelete}>Delete</button>}
    </div>
  </div>;
}

function RunDetails({ run }: { run: FinetuneRun }) {
  const [metrics, setMetrics] = useState<FinetuneMetrics | null>(null);
  const step = run.progress?.step;
  useEffect(() => {
    const controller = new AbortController();
    void getMetrics(run.id, controller.signal).then(setMetrics).catch(() => undefined);
    return () => controller.abort();
  }, [run.id, run.status, step]);
  const latest = metrics?.evaluations.at(-1);
  return <div className="sft-publish">
    <h3>{run.name}</h3>
    {metrics && metrics.train.length > 0 && <LossChart metrics={metrics}/>}
    {metrics?.start && <p className="dataset-caption">{metrics.start.trainExamples} training and {metrics.start.validationExamples} validation examples · {metrics.start.trainableParameters.toLocaleString()} trainable of {metrics.start.parameters.toLocaleString()} parameters · {metrics.start.deviceName}</p>}
    {run.checkpoints.length > 0 && <div className="inference-table-wrap"><table className="inference-table"><thead><tr><th>Step</th><th>Epoch</th><th>Train loss</th><th>Validation loss</th><th>Size</th></tr></thead>
      <tbody>{run.checkpoints.map((c) => <tr key={c.id}><td>{c.step}{c.best ? " · best" : ""}</td><td>{c.epoch.toFixed(2)}</td><td>{loss(c.trainLoss)}</td><td>{c.validationLoss === null ? "saved on stop" : loss(c.validationLoss)}</td><td>{formatBytes(c.sizeBytes)}</td></tr>)}</tbody></table></div>}
    {latest && latest.samples.length > 0 && <details><summary>Sample answers at step {latest.step}</summary>
      {latest.samples.map((s, i) => <div key={i} className="sft-example"><p><strong>{s.question}</strong></p><p>Model: {s.output || "(empty)"}</p><p className="dataset-caption">Reviewed answer: {s.expected}</p></div>)}</details>}
    <details><summary>Lineage</summary><p className="dataset-caption">Base {run.lineage.baseModel.repoId} @ {run.lineage.baseModel.revision.slice(0, 12)} (files {run.lineage.baseModel.filesSha256.slice(0, 12)}) · dataset version {run.lineage.dataset.version} (train {run.lineage.dataset.splits.train?.sha256.slice(0, 12)}) · template {run.lineage.templateVersion} · configuration {run.configSha256.slice(0, 12)}</p></details>
  </div>;
}

function LossChart({ metrics }: { metrics: FinetuneMetrics }) {
  const train = metrics.train;
  const evals = metrics.evaluations;
  const values = [...train.map((t) => t.loss), ...evals.map((e) => e.validationLoss)];
  const high = Math.max(...values), low = Math.min(...values);
  const lastStep = Math.max(metrics.start?.totalSteps ?? 1, train.at(-1)?.step ?? 1);
  const x = (s: number) => 42 + (s / lastStep) * 638;
  const y = (v: number) => 20 + (high === low ? 0.5 : (high - v) / (high - low)) * 150;
  return <figure className="training-loss"><figcaption>Training loss (line) and validation loss (dots) · step {train.at(-1)?.step} of {lastStep}</figcaption>
    <svg viewBox="0 0 700 195" role="img" aria-label={`Training loss ${train[0]?.loss.toFixed(3)} to ${train.at(-1)?.loss.toFixed(3)}; latest validation loss ${evals.at(-1)?.validationLoss.toFixed(3) ?? "none"}`}>
      <text x="0" y="24">{high.toFixed(2)}</text><text x="0" y="164">{low.toFixed(2)}</text>
      <line x1="42" y1="170" x2="680" y2="170" stroke="currentColor" opacity=".2"/>
      <polyline points={train.map((t) => `${x(t.step)},${y(t.loss)}`).join(" ")} fill="none" stroke="var(--accent, #42683a)" strokeWidth="2"/>
      {evals.map((e) => <circle key={e.step} cx={x(e.step)} cy={y(e.validationLoss)} r="4" fill="#b4452f"><title>Step {e.step}: validation {e.validationLoss.toFixed(4)}</title></circle>)}
      <text x="42" y="190">Step 0</text><text x="620" y="190">{lastStep}</text>
    </svg></figure>;
}
