import { useEffect, useMemo, useState } from "react";
import { ChevronLeft, ChevronRight, Download, Play, Scale, Trash2, Upload } from "lucide-react";
import type { BakeoffItem, BakeoffMetrics, BakeoffModel, BakeoffRun, BakeoffRunSummary, Review, ReviewClause, ReviewCorrect, ReviewSummary } from "../types/bakeoff";
import { getBakeoff, listBakeoffs, meetsThreshold, saveReview, THRESHOLDS } from "../services/bakeoff";
import type { BaseModel } from "../types/baseModels";
import type { BakeoffJob, PromptSet } from "../types/baseModelJobs";
import { listBaseModels } from "../services/baseModels";
import { deletePromptSet, isActive, listPromptSets, PROMPT_SET_EXAMPLE_URL, startBakeoff, uploadPromptSet } from "../services/baseModelJobs";
import { JobList } from "./BaseModelJobs";
import type { FinetuneRun } from "../types/finetune";
import { listRuns } from "../services/finetune";

const pct = (value: number | null | undefined) => (value === null || value === undefined ? "—" : `${Math.round(value * 100)}%`);
const shortName = (repoId: string) => repoId.split("/").pop() ?? repoId;
const emptyReview: Review = { correct: null, clauseSupported: null, banglaQuality: null, notes: null };

type MetricRow = { label: string; key: keyof BakeoffMetrics; rule?: keyof typeof THRESHOLDS; threshold?: string; format?: (v: number | null) => string };
const AUTO_ROWS: MetricRow[] = [
  { label: "All key facts present", key: "allFactsRate", rule: "allFactsRate", threshold: "≥ 85%" },
  { label: "Mean fact recall", key: "factRecall" },
  { label: "Clause cited", key: "citationRate", rule: "citationRate", threshold: "≥ 90%" },
  { label: "Abstains when the excerpt lacks the answer", key: "abstainRate", rule: "abstainRate", threshold: "≥ 90%" },
  { label: "Uses the exact abstention reply", key: "exactAbstainRate" },
  { label: "Abstains when it should answer", key: "falseAbstainRate", rule: "falseAbstainRate", threshold: "≤ 5%" },
  { label: "Answers mostly in Bangla", key: "banglaMajorityRate", rule: "banglaMajorityRate", threshold: "≥ 95%" },
  { label: "Repetitive answers", key: "repetitionRate" },
  { label: "Cut off at the token limit", key: "hitLimitRate" },
  { label: "Seconds per answer", key: "meanSecondsPerItem", format: (v) => (v === null ? "—" : v.toFixed(1)) },
];

function cellClass(rule: keyof typeof THRESHOLDS | undefined, value: number | null | undefined) {
  if (!rule) return undefined;
  const result = meetsThreshold(rule, value);
  return result === null ? undefined : result ? "bakeoff-pass" : "bakeoff-fail";
}

/** Zero-shot comparison of base models and human review of their answers (Step 15 Phase C). */
type Props = { jobs: BakeoffJob[]; runsVersion: number; modelsVersion: number; latestRun: string; onJobsChanged: () => void };

export function Bakeoff({ jobs, runsVersion, modelsVersion, latestRun, onJobsChanged }: Props) {
  const [runs, setRuns] = useState<BakeoffRunSummary[]>([]);
  const [runId, setRunId] = useState("");
  const [run, setRun] = useState<BakeoffRun | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");
  const [reload, setReload] = useState(0);
  useEffect(() => {
    const controller = new AbortController();
    void listBakeoffs(controller.signal).then((all) => {
      setRuns(all);
      setRunId((current) => (latestRun && all.some((r) => r.id === latestRun) ? latestRun : all.some((r) => r.id === current) ? current : all[0]?.id ?? ""));
      setReload((n) => n + 1);
    })
      .catch((e: unknown) => { if (!controller.signal.aborted) setError(e instanceof Error ? e.message : "Could not load bake-off runs."); })
      .finally(() => { if (!controller.signal.aborted) setLoading(false); });
    return () => controller.abort();
  }, [runsVersion, latestRun]);
  useEffect(() => {
    if (!runId) return;
    const controller = new AbortController();
    setRun(null); setError("");
    void getBakeoff(runId, controller.signal).then(setRun)
      .catch((e: unknown) => { if (!controller.signal.aborted) setError(e instanceof Error ? e.message : "Could not load the run."); });
    return () => controller.abort();
  }, [runId, reload]);
  const models = run?.models.filter((m) => !m.error) ?? [];
  return <section className="card training-runtime" aria-label="Base-model bake-off">
    <div className="card-heading"><div><span className="eyebrow">ZERO-SHOT BAKE-OFF · NO TRAINING</span><h2>Which base already answers well?</h2></div><Scale size={22}/></div>
    <p>Each base answers the same Bangla questions from a supplied manual excerpt, with greedy decoding. Automatic screens catch clear misses. Your review decides correctness and whether the cited clause supports the answer.</p>
    {error && <p className="error-banner" role="alert">{error}</p>}
    <StartRun runs={runs} selectedRun={runId} jobs={jobs} modelsVersion={modelsVersion} onStarted={onJobsChanged}/>
    <JobList jobs={jobs} onChanged={onJobsChanged} recent={2}/>
    {loading && <p role="status">Loading bake-off runs…</p>}
    {!loading && !runs.length && <p>No bake-off runs yet.</p>}
    {runs.length > 1 && <label>Run<select aria-label="Bake-off run" value={runId} onChange={(e) => setRunId(e.target.value)}>{runs.map((r) => <option key={r.id} value={r.id}>{r.id} · {r.promptSet.name} v{r.promptSet.version} · {r.models.length} model(s)</option>)}</select></label>}
    {runId && !run && !error && <p role="status">Loading run…</p>}
    {run && <>
      <p className="dataset-caption">Run {run.id} · prompt set {run.promptSet.name} v{run.promptSet.version} ({run.promptSet.items} items, SHA-256 {run.promptSet.sha256.slice(0, 12)}) · up to {run.maxNewTokens} new tokens{run.promptSet.provenance?.reviewStatus === "pending" && " · questions drafted by Claude, review pending"}</p>
      {run.models.filter((m) => m.error).map((m) => <p key={m.repoId} className="error-banner" role="alert">{m.repoId} failed: {m.error}</p>)}
      <Comparison models={models} summary={run.reviewSummary} items={run.items.length}/>
      {!!models.length && <ReviewPanel run={run} models={models} onReviewed={(repoId, itemId, review, summary) => setRun((current) => current && ({
        ...current,
        reviews: { ...current.reviews, [repoId]: { ...current.reviews[repoId], [itemId]: review } },
        reviewSummary: { ...current.reviewSummary, [repoId]: summary },
      }))}/>}
    </>}
  </section>;
}

/** Upload a prompt-set JSON file, download an example, or delete the selected set. */
function PromptSetTools({ selected, onSaved, onDeleted }: { selected?: PromptSet; onSaved: (file: string) => void; onDeleted: () => void }) {
  const [busy, setBusy] = useState(false);
  const [message, setMessage] = useState("");
  const [error, setError] = useState("");
  async function upload(file: File | undefined) {
    if (!file) return;
    setError(""); setMessage("");
    if (file.size > 5 * 1024 * 1024) { setError("The file is larger than 5 MB."); return; }
    setBusy(true);
    try {
      const saved = await uploadPromptSet(await file.text());
      setMessage(`Saved ${saved.name} v${saved.version} · ${saved.items} questions (${saved.insufficient} should be refused).`
        + (saved.unverifiedExcerpts ? ` ${saved.unverifiedExcerpts} excerpt(s) were not found word for word in the manuals; check that they were copied exactly.` : " Every excerpt was found in the manuals."));
      onSaved(saved.file);
    } catch (e) { setError(e instanceof Error ? e.message : "Could not upload the prompt set."); }
    finally { setBusy(false); }
  }
  async function remove() {
    if (!selected || !window.confirm(`Delete prompt set ${selected.file}? Bake-off runs that used it keep their own copy.`)) return;
    setBusy(true); setError(""); setMessage("");
    try { await deletePromptSet(selected.file); setMessage(`Deleted ${selected.file}.`); onDeleted(); }
    catch (e) { setError(e instanceof Error ? e.message : "Could not delete the prompt set."); }
    finally { setBusy(false); }
  }
  return <div className="prompt-set-tools">
    <div className="bakeoff-toolbar">
      <label className={`secondary file-button${busy ? " disabled" : ""}`}><Upload size={14}/> {busy ? "Checking…" : "Upload prompt set"}
        <input type="file" accept=".json,application/json" hidden disabled={busy} onChange={(e) => { void upload(e.target.files?.[0]); e.target.value = ""; }}/></label>
      <a className="text-button" href={PROMPT_SET_EXAMPLE_URL} download="prompt-set-example.json"><Download size={14}/> Example file</a>
      {selected && <button type="button" className="text-button" disabled={busy} onClick={() => void remove()}><Trash2 size={14}/> Delete {selected.file}</button>}
    </div>
    {error && <p className="basejob-error" role="alert">{error}</p>}
    {message && <p className="dataset-caption" role="status">{message}</p>}
    <details className="dataset-caption">
      <summary>Prompt-set file format</summary>
      <p>A JSON file with a <code>name</code> (lowercase letters, digits, hyphens) and a list of <code>items</code>. Each item has:</p>
      <ul>
        <li><code>question</code> in Bangla.</li>
        <li><code>excerpt</code>: the manual text the model must answer from, copied exactly. <code>source</code>: its label, such as "OM-A 7.5.2".</li>
        <li><code>kind</code>: <code>"answered"</code> (default) or <code>"insufficient"</code> when the excerpt does not contain the answer; the model should then refuse.</li>
        <li>For answered questions: <code>clause</code> (for example "7.5.2") and the expected <code>answer</code>, or <code>facts</code>: text patterns the answer must contain.</li>
      </ul>
      <p>The prompts are built with the studio template. Each upload is saved as a new version and never overwrites an earlier one. Excerpts from sections reserved for the final test are refused.</p>
    </details>
  </div>;
}

/** Queue a bake-off: choose the prompt set and confirmed models, as a new run or added to the selected run. */
function StartRun({ runs, selectedRun, jobs, modelsVersion, onStarted }: { runs: BakeoffRunSummary[]; selectedRun: string; jobs: BakeoffJob[]; modelsVersion: number; onStarted: () => void }) {
  const [sets, setSets] = useState<PromptSet[]>([]);
  const [models, setModels] = useState<BaseModel[]>([]);
  const [promptSet, setPromptSet] = useState("");
  const [chosen, setChosen] = useState<string[]>([]);
  const [adapters, setAdapters] = useState<string[]>([]);
  const [finetuned, setFinetuned] = useState<FinetuneRun[]>([]);
  const [maxNewTokens, setMaxNewTokens] = useState(384);
  const [target, setTarget] = useState<"new" | "add">("new");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [setsVersion, setSetsVersion] = useState(0);
  useEffect(() => {
    const controller = new AbortController();
    void Promise.all([listPromptSets(controller.signal), listBaseModels(controller.signal)]).then(([found, all]) => {
      const usable = found.filter((p) => !p.error);
      setSets(found);
      setPromptSet((current) => (usable.some((p) => p.file === current) ? current : usable[0]?.file || ""));
      const confirmed = all.filter((m) => m.licenseStatus === "confirmed");
      setModels(confirmed);
      setChosen((current) => current.filter((id) => confirmed.some((m) => m.id === id)));
    }).catch((e: unknown) => { if (!controller.signal.aborted) setError(e instanceof Error ? e.message : "Could not load prompt sets."); });
    void listRuns(controller.signal).then(setFinetuned).catch(() => undefined);
    return () => controller.abort();
  }, [modelsVersion, setsVersion]);
  const checkpoints = finetuned.flatMap((r) => r.checkpoints.filter((c) => c.validationLoss !== null).map((c) => ({ id: c.id, label: `${r.lineage.baseModel.repoId.split("/").pop()} + ${r.name} · step ${c.step}${c.best ? " (best)" : ""}` })));
  const existing = runs.find((r) => r.id === selectedRun);
  const chosenSet = sets.find((p) => p.file === promptSet);
  const mismatch = target === "add" && existing && (existing.maxNewTokens !== maxNewTokens || (chosenSet?.sha256 && existing.promptSet.sha256 !== chosenSet.sha256));
  const running = jobs.some(isActive);
  async function start() {
    setBusy(true); setError("");
    try { await startBakeoff(promptSet, chosen, maxNewTokens, target === "add" ? selectedRun : undefined, adapters); onStarted(); }
    catch (e) { setError(e instanceof Error ? e.message : "Could not start the bake-off."); }
    finally { setBusy(false); }
  }
  return <div className="bakeoff-start" aria-label="Run a bake-off">
    <h3>Run a bake-off</h3>
    {error && <p className="error-banner" role="alert">{error}</p>}
    {!sets.length ? <p className="dataset-caption">No prompt set yet. Upload one below.</p>
      : <label>Prompt set<select aria-label="Prompt set" value={promptSet} onChange={(e) => setPromptSet(e.target.value)}>{sets.map((p) => <option key={p.file} value={p.file} disabled={!!p.error}>{p.error ? `${p.file} (unreadable)` : `${p.name} v${p.version} · ${p.items} questions (${p.insufficient} should be refused)`}</option>)}</select></label>}
    <PromptSetTools selected={chosenSet} onSaved={(file) => { setPromptSet(file); setSetsVersion((n) => n + 1); }}
      onDeleted={() => { setPromptSet(""); setSetsVersion((n) => n + 1); }}/>
    {!models.length ? <p className="dataset-caption">No base model with a confirmed license yet. Import one above and confirm its license.</p>
      : <fieldset><legend className="dataset-caption">Models (license confirmed)</legend>{models.map((m) => <label key={m.id}><input type="checkbox" checked={chosen.includes(m.id)} onChange={(e) => setChosen(e.target.checked ? [...chosen, m.id] : chosen.filter((id) => id !== m.id))}/>{m.repoId}</label>)}</fieldset>}
    {checkpoints.length > 0 && <fieldset><legend className="dataset-caption">Fine-tuned checkpoints (base + LoRA adapter, same prompts and decoding)</legend>{checkpoints.map((c) => <label key={c.id}><input type="checkbox" checked={adapters.includes(c.id)} onChange={(e) => setAdapters(e.target.checked ? [...adapters, c.id] : adapters.filter((id) => id !== c.id))}/>{c.label}</label>)}</fieldset>}
    <div className="bakeoff-toolbar">
      <label>Max new tokens<input type="number" min={32} max={2048} step={32} value={maxNewTokens} onChange={(e) => setMaxNewTokens(Number(e.target.value))}/></label>
      <label className="inline-choice"><input type="radio" name="bakeoff-target" checked={target === "new"} onChange={() => setTarget("new")}/>New run</label>
      {existing && <label className="inline-choice"><input type="radio" name="bakeoff-target" checked={target === "add"} onChange={() => setTarget("add")}/>Add to run {existing.id}</label>}
      <button className="primary" disabled={busy || running || !promptSet || !(chosen.length + adapters.length) || maxNewTokens < 32 || maxNewTokens > 2048 || !!mismatch} onClick={() => void start()}><Play size={14}/> Start</button>
    </div>
    {mismatch && <p className="basejob-error">Run {existing?.id} used {existing?.promptSet.name} v{existing?.promptSet.version} with {existing?.maxNewTokens} tokens. Match those or start a new run.</p>}
    {running && <p className="dataset-caption">A bake-off is already queued or running.</p>}
    <p className="dataset-caption">Runs on the GPU after other training or inference jobs. Each model is re-hashed before it is loaded.</p>
  </div>;
}

function Comparison({ models, summary, items }: { models: BakeoffModel[]; summary: Record<string, ReviewSummary>; items: number }) {
  if (!models.length) return <p>No model in this run completed.</p>;
  return <div className="inference-table-wrap"><table className="inference-table bakeoff-table">
    <caption>Automatic screens and human review · thresholds are proposed until you confirm them</caption>
    <thead><tr><th>Measure</th><th>Threshold</th>{models.map((m) => <th key={m.repoId} title={`${m.repoId}@${m.revision}`}>{shortName(m.repoId)}</th>)}</tr></thead>
    <tbody>
      {AUTO_ROWS.map((row) => <tr key={row.key}><th>{row.label}</th><td>{row.threshold ?? ""}</td>
        {models.map((m) => { const value = m.metrics?.[row.key] as number | null | undefined; return <td key={m.repoId} className={cellClass(row.rule, value)}>{row.format ? row.format(value ?? null) : pct(value)}</td>; })}</tr>)}
      <tr><th>General Bangla bits per character (forgetting check; compare with the base)</th><td></td>{models.map((m) => <td key={m.repoId}>{m.runtime?.generalBanglaBitsPerChar?.toFixed(3) ?? "—"}</td>)}</tr>
      <tr><th>Tokens per Bangla character (lower fits more text)</th><td></td>{models.map((m) => <td key={m.repoId}>{m.runtime?.tokensPerBanglaChar?.toFixed(2) ?? "—"}</td>)}</tr>
      <tr><th>Reviewed answers correct</th><td>≥ 90%</td>{models.map((m) => { const s = summary[m.repoId]; return <td key={m.repoId} className={cellClass("correctRate", s?.correctRate)}>{s?.reviewed ? `${pct(s.correctRate)} of ${s.reviewed}/${items}` : `not reviewed (0/${items})`}</td>; })}</tr>
      <tr><th>Unsupported citations (reviewed)</th><td>0</td>{models.map((m) => { const s = summary[m.repoId]; return <td key={m.repoId} className={s?.reviewed ? cellClass("unsupportedCitations", s.unsupportedCitations) : undefined}>{s?.reviewed ? s.unsupportedCitations : "—"}</td>; })}</tr>
      <tr><th>Mean Bangla quality (1–5)</th><td></td>{models.map((m) => <td key={m.repoId}>{summary[m.repoId]?.meanBanglaQuality ?? "—"}</td>)}</tr>
    </tbody>
  </table></div>;
}

const isReviewed = (run: BakeoffRun, models: BakeoffModel[], item: BakeoffItem) =>
  models.every((m) => !!run.reviews[m.repoId]?.[item.id]?.correct);

function ReviewPanel({ run, models, onReviewed }: { run: BakeoffRun; models: BakeoffModel[]; onReviewed: (repoId: string, itemId: string, review: Review, summary: ReviewSummary) => void }) {
  const [kind, setKind] = useState<"all" | BakeoffItem["kind"]>("all");
  const [unreviewedOnly, setUnreviewedOnly] = useState(false);
  const [position, setPosition] = useState(0);
  const visible = useMemo(() => run.items.filter((item) => (kind === "all" || item.kind === kind) && (!unreviewedOnly || !isReviewed(run, models, item))),
    [run.items, run.reviews, models, kind, unreviewedOnly]);
  const reviewed = (item: BakeoffItem) => isReviewed(run, models, item);
  const index = Math.min(position, Math.max(visible.length - 1, 0));
  const item = visible[index];
  const done = run.items.filter(reviewed).length;
  return <div className="bakeoff-review">
    <div className="card-heading"><div><span className="eyebrow">ANSWER REVIEW</span><h3>{done} of {run.items.length} items reviewed for every model</h3></div></div>
    <div className="bakeoff-toolbar">
      <label>Show<select aria-label="Item kind" value={kind} onChange={(e) => { setKind(e.target.value as typeof kind); setPosition(0); }}><option value="all">All items</option><option value="answered">Answerable</option><option value="insufficient">Excerpt lacks the answer</option></select></label>
      <label className="bakeoff-check"><input type="checkbox" checked={unreviewedOnly} onChange={(e) => { setUnreviewedOnly(e.target.checked); setPosition(0); }}/> Not fully reviewed only</label>
      <button className="secondary" aria-label="Previous item" disabled={index === 0} onClick={() => setPosition(index - 1)}><ChevronLeft size={14}/>Previous</button>
      <span role="status">{visible.length ? `Item ${index + 1} of ${visible.length}` : "No items match"}</span>
      <button className="secondary" aria-label="Next item" disabled={index >= visible.length - 1} onClick={() => setPosition(index + 1)}>Next<ChevronRight size={14}/></button>
    </div>
    {item && <article className="bakeoff-item">
      <div><span className="pill">{item.kind === "answered" ? "ANSWERABLE" : "EXCERPT LACKS THE ANSWER"}</span> <span className="dataset-caption">{item.id} · {item.sourceLabel} · expected clause {item.clause}</span></div>
      <h3 lang="bn">{item.question}</h3>
      <p><strong>Reference:</strong> {item.expected}</p>
      <details><summary>Source excerpt given to the model</summary><pre className="bakeoff-excerpt">{item.excerpt}</pre></details>
      <div className="bakeoff-answers">{models.map((m) => <Answer key={`${m.repoId}-${item.id}`} run={run} model={m} item={item} onReviewed={onReviewed}/>)}</div>
    </article>}
  </div>;
}

function Answer({ run, model, item, onReviewed }: { run: BakeoffRun; model: BakeoffModel; item: BakeoffItem; onReviewed: (repoId: string, itemId: string, review: Review, summary: ReviewSummary) => void }) {
  const output = run.outputs[model.repoId]?.[item.id];
  const saved = run.reviews[model.repoId]?.[item.id] ?? emptyReview;
  const [notes, setNotes] = useState(saved.notes ?? "");
  const [status, setStatus] = useState("");
  const scores = output?.scores;
  async function save(change: Partial<Review>) {
    const next = { ...saved, notes: notes || null, ...change };
    setStatus("Saving…");
    try { const result = await saveReview(run.id, model.repoId, item.id, next); onReviewed(model.repoId, item.id, result.review, result.summary); setStatus("Saved"); }
    catch (e) { setStatus(e instanceof Error ? `Not saved: ${e.message}` : "Not saved"); }
  }
  const choice = <T extends string>(label: string, value: T | null, options: [T, string][], field: keyof Review) =>
    <div className="bakeoff-choice" role="group" aria-label={`${label} · ${shortName(model.repoId)}`}><span>{label}</span>{options.map(([option, text]) =>
      <button key={option} type="button" className={value === option ? "primary" : "secondary"} aria-pressed={value === option} onClick={() => void save({ [field]: value === option ? null : option })}>{text}</button>)}</div>;
  return <div className="bakeoff-answer">
    <h4 title={`${model.repoId}@${model.revision}`}>{shortName(model.repoId)}</h4>
    {!output ? <p>No output.</p> : <>
      <p className="bakeoff-output" lang="bn">{output.output || <em>(empty answer)</em>}</p>
      <div className="training-versions">
        {item.kind === "answered" && scores && <><span className="pill">FACTS {pct(scores.factRecall)}</span><span className="pill">{scores.cited ? "CLAUSE CITED" : "NO CLAUSE"}</span>{scores.falseAbstain && <span className="pill">ABSTAINED</span>}</>}
        {item.kind === "insufficient" && scores && <span className="pill">{scores.correctAbstain ? (scores.exactAbstain ? "EXACT ABSTENTION" : "ABSTAINED") : "DID NOT ABSTAIN"}</span>}
        {output.hitLimit && <span className="pill">CUT OFF</span>}{scores && scores.repetition > 0.2 && <span className="pill">REPETITIVE</span>}
        <span className="pill">{output.outputTokens} TOKENS · {output.seconds.toFixed(1)} S</span>
      </div>
    </>}
    {choice<ReviewCorrect>(item.kind === "answered" ? "Correct" : "Correctly declined", saved.correct, [["yes", "Yes"], ["partial", "Partly"], ["no", "No"]], "correct")}
    {choice<ReviewClause>("Clause supports it", saved.clauseSupported, [["yes", "Yes"], ["no", "No"], ["not-applicable", "N/A"]], "clauseSupported")}
    <label>Bangla quality<select aria-label={`Bangla quality · ${shortName(model.repoId)}`} value={saved.banglaQuality ?? ""} onChange={(e) => void save({ banglaQuality: e.target.value ? Number(e.target.value) : null })}><option value="">Not rated</option>{[1, 2, 3, 4, 5].map((n) => <option key={n} value={n}>{n} · {["unusable", "poor", "understandable", "good", "natural"][n - 1]}</option>)}</select></label>
    <label>Notes<textarea rows={2} maxLength={2000} value={notes} onChange={(e) => setNotes(e.target.value)} onBlur={() => { if ((notes || null) !== saved.notes) void save({ notes: notes || null }); }}/></label>
    {status && <span className="dataset-caption" role="status">{status}</span>}
  </div>;
}
