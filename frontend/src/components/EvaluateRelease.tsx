import { useCallback, useEffect, useMemo, useState } from "react";
import { PackageCheck } from "lucide-react";
import type { BaseModel } from "../types/baseModels";
import type { BaseModelJob } from "../types/baseModelJobs";
import type { BakeoffRunSummary } from "../types/bakeoff";
import type { FinetuneRun } from "../types/finetune";
import type { SftVersion } from "../types/sft";
import type { Comparison, FinalTest, Release, Threshold } from "../types/evaluation";
import { listBaseModels } from "../services/baseModels";
import { listBakeoffs } from "../services/bakeoff";
import { listRuns } from "../services/finetune";
import { listVersions } from "../services/sft";
import { formatBytes, isActive } from "../services/baseModelJobs";
import {
  adapterKey, askJobs, askModel, createRelease, deleteRelease, describeChange, getComparison, listFinalTests, listReleases,
  openFinalTest, releaseDownloadUrl, releaseReport, verdict, verifyRelease,
} from "../services/evaluation";
import { JobList } from "./BaseModelJobs";

const message = (e: unknown, fallback: string) => (e instanceof Error ? e.message : fallback);
const REVIEWER_KEY = "studio.sft.reviewer";

interface Candidate { value: string; label: string; key: string; baseModelId: string; checkpointId: string | null }

function useCandidates(modelsVersion: number, refresh: number) {
  const [models, setModels] = useState<BaseModel[]>([]);
  const [runs, setRuns] = useState<FinetuneRun[]>([]);
  useEffect(() => {
    const controller = new AbortController();
    void Promise.all([listBaseModels(controller.signal), listRuns(controller.signal)])
      .then(([m, r]) => { setModels(m.filter((x) => x.licenseStatus === "confirmed")); setRuns(r); }).catch(() => undefined);
    return () => controller.abort();
  }, [modelsVersion, refresh]);
  const candidates = useMemo<Candidate[]>(() => [
    ...models.map((m) => ({ value: `base:${m.id}`, label: `${m.repoId} (zero-shot)`, key: m.repoId, baseModelId: m.id, checkpointId: null })),
    ...runs.flatMap((r) => r.checkpoints.filter((c) => c.validationLoss !== null).map((c) => ({
      value: `ckpt:${c.id}`, label: `${r.lineage.baseModel.repoId.split("/").pop()} + ${r.name} · step ${c.step}${c.best ? " (best)" : ""}`,
      key: adapterKey(r.lineage.baseModel.repoId, r.id, c.step), baseModelId: r.baseModelId, checkpointId: c.id }))),
  ], [models, runs]);
  return { models, runs, candidates };
}

/** Phase F: ask a candidate, compare with the zero-shot base, open the final test once, and release. */
export function EvaluateRelease({ jobs, modelsVersion, runsVersion, onJobsChanged }: {
  jobs: BaseModelJob[]; modelsVersion: number; runsVersion: number; onJobsChanged: () => void;
}) {
  const finished = jobs.filter((j) => !isActive(j)).length;
  const { models, runs, candidates } = useCandidates(modelsVersion, finished);
  const [bakeoffs, setBakeoffs] = useState<BakeoffRunSummary[]>([]);
  const [reviewer, setReviewer] = useState(() => localStorage.getItem(REVIEWER_KEY) ?? "");
  useEffect(() => {
    const controller = new AbortController();
    void listBakeoffs(controller.signal).then(setBakeoffs).catch(() => undefined);
    return () => controller.abort();
  }, [runsVersion, finished]);
  useEffect(() => { localStorage.setItem(REVIEWER_KEY, reviewer); }, [reviewer]);
  return <section className="card training-runtime" aria-label="Evaluate and release">
    <div className="card-heading"><div><span className="eyebrow">PHASE F · EVALUATE AND RELEASE</span><h2>Did fine-tuning beat the zero-shot base?</h2></div><PackageCheck size={22}/></div>
    <p>To compare a fine-tuned checkpoint with its base, add both to a bake-off above: same prompts, chat template and greedy decoding, plus a general-Bangla text check for forgetting. Then open the reserved final test once, and package the chosen adapter.</p>
    <label className="sft-reviewer">Your name<input value={reviewer} maxLength={120} placeholder="Recorded on the final test and releases" onChange={(e) => setReviewer(e.target.value)}/></label>
    <JobList jobs={jobs.filter((j) => j.kind !== "ask")} onChanged={onJobsChanged}/>
    <Ask candidates={candidates} jobs={askJobs(jobs)} onStarted={onJobsChanged}/>
    <Compare bakeoffs={bakeoffs} candidates={candidates}/>
    <FinalTestPanel models={models} runs={runs} bakeoffs={bakeoffs} reviewer={reviewer} onStarted={onJobsChanged}/>
    <Releases runs={runs} bakeoffs={bakeoffs} reviewer={reviewer} jobs={jobs} onStarted={onJobsChanged}/>
  </section>;
}

function Ask({ candidates, jobs, onStarted }: { candidates: Candidate[]; jobs: ReturnType<typeof askJobs>; onStarted: () => void }) {
  const [choice, setChoice] = useState("");
  const [label, setLabel] = useState("");
  const [excerpt, setExcerpt] = useState("");
  const [question, setQuestion] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const chosen = candidates.find((c) => c.value === choice) ?? candidates[0];
  async function submit() {
    if (!chosen) return;
    setBusy(true); setError("");
    try {
      await askModel({ baseModelId: chosen.checkpointId ? null : chosen.baseModelId, checkpointId: chosen.checkpointId,
        sourceLabel: label.trim(), excerpt: excerpt.trim(), question: question.trim(), maxNewTokens: 384 });
      onStarted();
    } catch (e) { setError(message(e, "Could not ask the model.")); }
    finally { setBusy(false); }
  }
  return <details className="sft-plan">
    <summary><strong>Ask a model</strong> · one excerpt and question, answered with the frozen template</summary>
    {error && <p className="error-banner" role="alert">{error}</p>}
    {!candidates.length ? <p className="dataset-caption">Import a base model and confirm its license first.</p> : <>
      <div className="sft-row">
        <label>Model<select value={chosen?.value} onChange={(e) => setChoice(e.target.value)}>{candidates.map((c) => <option key={c.value} value={c.value}>{c.label}</option>)}</select></label>
        <label>Source label<input value={label} maxLength={120} placeholder="OM-A 7.8" onChange={(e) => setLabel(e.target.value)}/></label>
      </div>
      <label>Excerpt<textarea rows={5} value={excerpt} maxLength={12000} placeholder="Paste the manual text the answer must come from" onChange={(e) => setExcerpt(e.target.value)}/></label>
      <label>Question<input value={question} maxLength={1000} onChange={(e) => setQuestion(e.target.value)}/></label>
      <div className="bakeoff-toolbar"><button className="primary" disabled={busy || !label.trim() || !excerpt.trim() || !question.trim()} onClick={() => void submit()}>Ask</button>
        <span className="dataset-caption">Runs on the GPU queue; it waits while training or a bake-off runs.</span></div>
    </>}
    {jobs.slice(0, 4).map((job) => <div key={job.id} className={`basejob ${job.status}`}>
      <div className="basejob-head"><strong>{job.request.question.slice(0, 80)}</strong><span className="pill">{job.status}</span></div>
      {job.result ? <><p className="sft-answer">{job.result.output || "(empty answer)"}</p>
        <p className="dataset-caption">{job.result.model} · {job.result.outputTokens} tokens · {job.result.seconds.toFixed(1)} s{job.result.hitLimit ? " · cut off" : ""}</p></>
        : job.error ? <p className="basejob-error">{job.error}</p> : <p className="dataset-caption">Waiting for the GPU…</p>}
    </div>)}
  </details>;
}

function ComparisonTable({ comparison }: { comparison: Comparison }) {
  const pct = (v: number | null) => (v === null ? "—" : `${(v * 100).toFixed(1)}%`);
  return <>
    <p><strong>{verdict(comparison)}</strong></p>
    <div className="inference-table-wrap"><table className="inference-table">
      <thead><tr><th>Measure</th><th>Zero-shot base</th><th>Fine-tuned</th><th>Change</th></tr></thead>
      <tbody>{comparison.rows.map((r) => {
        const raw = r.measure === "generalBanglaBitsPerChar" || r.measure === "unsupportedCitations";
        const show = (v: number | null) => (raw ? (v === null ? "—" : String(v)) : pct(v));
        return <tr key={r.measure}><th>{r.label}</th><td>{show(r.baseline)}</td><td>{show(r.candidate)}</td>
          <td className={r.better === null ? undefined : r.better ? "bakeoff-pass" : "bakeoff-fail"}>{describeChange(r.change, r.better, !raw)}</td></tr>;
      })}</tbody>
    </table></div>
    <p className="dataset-caption">{comparison.items} items · reviewed answers: fine-tuned {comparison.reviewed.candidate}, base {comparison.reviewed.baseline}. Review answers in the bake-off above for the reviewed rows.</p>
  </>;
}

function Compare({ bakeoffs, candidates }: { bakeoffs: BakeoffRunSummary[]; candidates: Candidate[] }) {
  const options = bakeoffs.flatMap((run) => run.models.filter((m) => m.repoId.includes("+lora-") && !m.error)
    .map((m) => ({ value: `${run.id}|${m.repoId}`, label: `${run.id} · ${run.promptSet.name} · ${candidates.find((c) => c.key === m.repoId)?.label ?? m.repoId}` })));
  const [choice, setChoice] = useState("");
  const [comparison, setComparison] = useState<Comparison | null>(null);
  const [error, setError] = useState("");
  const selected = choice || options[0]?.value || "";
  useEffect(() => {
    if (!selected) return;
    const [run, key] = selected.split("|");
    const controller = new AbortController();
    void getComparison(run, key, controller.signal).then((c) => { setComparison(c); setError(""); })
      .catch((e: unknown) => { if (!controller.signal.aborted) setError(message(e, "Could not compare.")); });
    return () => controller.abort();
  }, [selected]);
  return <details className="sft-plan" open={options.length > 0}>
    <summary><strong>Compare with the zero-shot base</strong></summary>
    {!options.length ? <p className="dataset-caption">No bake-off includes a fine-tuned checkpoint yet. In the bake-off above, tick the base and its checkpoint and start a run.</p> : <>
      <label>Run and candidate<select value={selected} onChange={(e) => setChoice(e.target.value)}>{options.map((o) => <option key={o.value} value={o.value}>{o.label}</option>)}</select></label>
      {error && <p className="error-banner" role="alert">{error}</p>}
      {comparison && <ComparisonTable comparison={comparison}/>}
    </>}
  </details>;
}

const THRESHOLD_LABELS: Record<string, string> = {
  allFactsRate: "All key facts present", citationRate: "Clause cited", abstainRate: "Correct abstention",
  falseAbstainRate: "False abstention", banglaMajorityRate: "Bangla-majority answers", reviewedCorrectRate: "Reviewed answers correct",
  unsupportedCitations: "Unsupported citations",
};

function FinalTestPanel({ models, runs, bakeoffs, reviewer, onStarted }: { models: BaseModel[]; runs: FinetuneRun[]; bakeoffs: BakeoffRunSummary[]; reviewer: string; onStarted: () => void }) {
  const [versions, setVersions] = useState<SftVersion[]>([]);
  const [tests, setTests] = useState<FinalTest[]>([]);
  const [thresholds, setThresholds] = useState<Record<string, Threshold>>({});
  const [versionId, setVersionId] = useState("");
  const [baseId, setBaseId] = useState("");
  const [chosen, setChosen] = useState<string[]>([]);
  const [note, setNote] = useState("");
  const [confirm, setConfirm] = useState(false);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const load = useCallback(async () => {
    const [v, t] = await Promise.all([listVersions(), listFinalTests()]);
    setVersions(v); setTests(t.finalTests); setThresholds(t.thresholds);
  }, []);
  useEffect(() => { void load().catch(() => undefined); }, [load]);
  const version = versions.find((v) => v.id === versionId) ?? versions[0];
  const base = models.find((m) => m.id === baseId) ?? models[0];
  const opened = version ? tests.find((t) => t.sftVersionId === version.id) : undefined;
  const checkpoints = runs.filter((r) => base && r.baseModelId === base.id)
    .flatMap((r) => r.checkpoints.filter((c) => c.validationLoss !== null).map((c) => ({ id: c.id, label: `${r.name} · step ${c.step}${c.best ? " (best)" : ""}` })));
  const testCount = version?.manifest.splits.test.examples ?? 0;
  async function open() {
    if (!version || !base) return;
    setBusy(true); setError("");
    try {
      await openFinalTest({ sftVersionId: version.id, baseModelId: base.id, checkpointIds: chosen, maxNewTokens: 384,
        frozenBy: reviewer.trim(), note: note.trim() || null, confirm });
      setConfirm(false); setChosen([]); await load(); onStarted();
    } catch (e) { setError(message(e, "Could not open the final test.")); }
    finally { setBusy(false); }
  }
  return <details className="sft-plan">
    <summary><strong>Final test</strong> · the reserved test split, opened once per dataset version</summary>
    {error && <p className="error-banner" role="alert">{error}</p>}
    {tests.map((t) => {
      const run = bakeoffs.find((b) => b.id === t.runId);
      return <div key={t.id} className="basejob completed"><p><strong>Dataset version {t.protocol.datasetVersion}</strong> · opened by {t.frozenBy} on {t.createdAt.slice(0, 16).replace("T", " ")} · {t.protocol.promptSet.items} items · candidates {t.protocol.candidates.map((c) => c.key.split("/").pop()).join(", ")}</p>
        <p className="dataset-caption">{run ? `Results are in bake-off run ${t.runId} above: review its answers there, then compare here.` : `Run ${t.runId} has no results yet; see the job list.`}</p>
        {run && t.protocol.candidates.filter((c) => c.key.includes("+lora-")).map((c) => <FinalComparison key={c.key} runId={t.runId} candidate={c.key}/>)}
      </div>;
    })}
    {!versions.length || !models.length ? <p className="dataset-caption">Needs a published dataset version and a base model.</p> : opened ? null : <>
      <p className="dataset-caption">Before opening: choose the candidates using validation and development results only. After opening, candidates and thresholds cannot change, and this dataset version's final test cannot be opened again.</p>
      <div className="sft-row">
        <label>Q&A dataset version<select value={version?.id} onChange={(e) => setVersionId(e.target.value)}>{versions.map((v) => <option key={v.id} value={v.id} disabled={tests.some((t) => t.sftVersionId === v.id)}>Version {v.version} · {v.manifest.splits.test.examples} final-test examples</option>)}</select></label>
        <label>Zero-shot base<select value={base?.id} onChange={(e) => { setBaseId(e.target.value); setChosen([]); }}>{models.map((m) => <option key={m.id} value={m.id}>{m.repoId}</option>)}</select></label>
      </div>
      {checkpoints.length ? <fieldset><legend className="dataset-caption">Fine-tuned checkpoints to test</legend>{checkpoints.map((c) => <label key={c.id}><input type="checkbox" checked={chosen.includes(c.id)} onChange={(e) => setChosen(e.target.checked ? [...chosen, c.id] : chosen.filter((id) => id !== c.id))}/>{c.label}</label>)}</fieldset>
        : <p className="dataset-caption">No validated checkpoint of this base yet.</p>}
      <div className="inference-table-wrap"><table className="inference-table"><caption>Frozen pass thresholds</caption><tbody>
        {Object.entries(thresholds).map(([k, [op, v]]) => <tr key={k}><th>{THRESHOLD_LABELS[k] ?? k}</th><td>{op === ">=" ? "≥" : "≤"} {k === "unsupportedCitations" ? v : `${Math.round(v * 100)}%`}</td></tr>)}
      </tbody></table></div>
      <label>Note<input value={note} maxLength={2000} placeholder="Why these candidates" onChange={(e) => setNote(e.target.value)}/></label>
      <label className="bakeoff-check"><input type="checkbox" checked={confirm} onChange={(e) => setConfirm(e.target.checked)}/>The candidates and thresholds are final. Open the final test of version {version?.version} once.</label>
      <div className="bakeoff-toolbar">
        <button className="primary" disabled={busy || !confirm || !chosen.length || !reviewer.trim() || !testCount} onClick={() => void open()}>Open final test</button>
        {!testCount && <span className="dataset-caption">This version has no final-test examples.</span>}
        {!reviewer.trim() && <span className="dataset-caption">Enter your name above.</span>}
      </div>
    </>}
  </details>;
}

function FinalComparison({ runId, candidate }: { runId: string; candidate: string }) {
  const [comparison, setComparison] = useState<Comparison | null>(null);
  useEffect(() => {
    const controller = new AbortController();
    void getComparison(runId, candidate, controller.signal).then(setComparison).catch(() => undefined);
    return () => controller.abort();
  }, [runId, candidate]);
  return comparison ? <ComparisonTable comparison={comparison}/> : null;
}

function Releases({ runs, bakeoffs, reviewer, jobs, onStarted }: { runs: FinetuneRun[]; bakeoffs: BakeoffRunSummary[]; reviewer: string; jobs: BaseModelJob[]; onStarted: () => void }) {
  const [releases, setReleases] = useState<Release[]>([]);
  const [name, setName] = useState("");
  const [checkpointId, setCheckpointId] = useState("");
  const [evaluationRuns, setEvaluationRuns] = useState<string[]>([]);
  const [limitations, setLimitations] = useState("");
  const [report, setReport] = useState<{ id: string; markdown: string } | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const finished = jobs.filter((j) => (j.kind === "release" || j.kind === "release-verify") && !isActive(j)).length;
  const load = useCallback(() => listReleases().then(setReleases).catch(() => undefined), []);
  useEffect(() => { void load(); }, [load, finished]);
  const options = runs.flatMap((r) => r.checkpoints.filter((c) => c.validationLoss !== null)
    .map((c) => ({ id: c.id, key: adapterKey(r.lineage.baseModel.repoId, r.id, c.step), label: `${r.lineage.baseModel.repoId.split("/").pop()} + ${r.name} · step ${c.step}${c.best ? " (best)" : ""}` })));
  const chosen = options.find((o) => o.id === checkpointId) ?? options[0];
  const containing = bakeoffs.filter((b) => chosen && b.models.some((m) => m.repoId === chosen.key && !m.error));
  async function act(operation: () => Promise<unknown>, fallback: string) {
    setBusy(true); setError("");
    try { await operation(); await load(); onStarted(); } catch (e) { setError(message(e, fallback)); }
    finally { setBusy(false); }
  }
  return <details className="sft-plan">
    <summary><strong>Release packages</strong> · adapter, base reference, tokenizer, reports and recorded samples</summary>
    {error && <p className="error-banner" role="alert">{error}</p>}
    {options.length > 0 && <>
      <div className="sft-row">
        <label>Name<input value={name} maxLength={120} placeholder="aviation-qa-lora-v1" onChange={(e) => setName(e.target.value)}/></label>
        <label>Checkpoint<select value={chosen?.id} onChange={(e) => { setCheckpointId(e.target.value); setEvaluationRuns([]); }}>{options.map((o) => <option key={o.id} value={o.id}>{o.label}</option>)}</select></label>
      </div>
      {containing.length ? <fieldset><legend className="dataset-caption">Evaluation runs to include</legend>{containing.map((b) => <label key={b.id}><input type="checkbox" checked={evaluationRuns.includes(b.id)} onChange={(e) => setEvaluationRuns(e.target.checked ? [...evaluationRuns, b.id] : evaluationRuns.filter((id) => id !== b.id))}/>{b.id} · {b.promptSet.name} v{b.promptSet.version}</label>)}</fieldset>
        : <p className="dataset-caption">No bake-off includes this checkpoint, so the release would have no comparison with the zero-shot base.</p>}
      <label>Known limitations<textarea rows={3} value={limitations} maxLength={8000} placeholder="What the adapter must not be used for, failure cases seen in review…" onChange={(e) => setLimitations(e.target.value)}/></label>
      <div className="bakeoff-toolbar"><button className="primary" disabled={busy || !name.trim() || !limitations.trim() || !reviewer.trim() || !chosen}
        onClick={() => chosen && void act(() => createRelease({ name: name.trim(), checkpointId: chosen.id, evaluationRuns, limitations: limitations.trim(), createdBy: reviewer.trim() }).then(() => { setName(""); setLimitations(""); setEvaluationRuns([]); }), "Could not create the release.")}>Build release</button>
        {!reviewer.trim() && <span className="dataset-caption">Enter your name above.</span>}</div>
    </>}
    {!options.length && <p className="dataset-caption">Train a LoRA run first.</p>}
    {releases.map((r) => <div key={r.id} className={`basejob ${r.status === "ready" ? "completed" : r.status}`}>
      <div className="basejob-head"><strong>{r.name}</strong><span className="pill">{r.status}</span></div>
      <p className="dataset-caption">{r.request.candidate} · by {r.createdBy} · {r.createdAt.slice(0, 16).replace("T", " ")}{r.manifest?.zip ? ` · ${Object.keys(r.manifest.files).length} files, ${formatBytes(r.manifest.zip.sizeBytes)}` : ""}</p>
      {r.error && <p className="basejob-error">{r.error}</p>}
      {r.manifest?.comparisons.map((c) => <p key={c.runId} className="dataset-caption">{c.finalTest ? "Final test" : "Bake-off"} {c.runId}: {c.primary.label.toLowerCase()} {describeChange(c.primary.change, c.primary.better)} versus {c.baseline ?? "no baseline"}</p>)}
      {r.verification && <p className={r.verification.passed ? "dataset-caption" : "basejob-error"}>{r.verification.passed
        ? `Restore check passed: ${r.verification.matched} of ${r.verification.samples} recorded samples reproduced exactly (${r.verification.checkedAt.slice(0, 16).replace("T", " ")}).`
        : `Restore check failed: ${r.verification.error ?? `${r.verification.matched} of ${r.verification.samples} samples matched`}.`}</p>}
      <div className="training-actions">
        {r.status === "ready" && <a className="secondary" href={releaseDownloadUrl(r.id)}>Download zip</a>}
        {r.status === "ready" && <button disabled={busy} onClick={() => void act(() => verifyRelease(r.id), "Could not start the check.")}>Check restore</button>}
        {r.status === "ready" && <button onClick={() => void releaseReport(r.id).then((x) => setReport({ id: r.id, markdown: x.markdown })).catch((e: unknown) => setError(message(e, "No report.")))}>View report</button>}
        <button disabled={busy} onClick={() => { if (window.confirm(`Delete release "${r.name}"?`)) void act(() => deleteRelease(r.id), "Could not delete the release."); }}>Delete</button>
      </div>
      {report?.id === r.id && <pre className="release-report">{report.markdown}</pre>}
    </div>)}
  </details>;
}
