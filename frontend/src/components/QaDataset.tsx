import { useCallback, useEffect, useMemo, useState } from "react";
import { ChevronLeft, ChevronRight, ClipboardCheck } from "lucide-react";
import type { BaseModel } from "../types/baseModels";
import type { SftDraftFile, SftEditable, SftExample, SftPlan, SftPreview, SftSplit, SftSummary, SftVersion } from "../types/sft";
import { listBaseModels } from "../services/baseModels";
import {
  changedFields, editExample, getSftSummary, getSplitPlan, importDraftFile, listDraftFiles, listExamples, listVersions,
  parseClauses, previewTokens, publishVersion, reviewExample, saveSplitPlan,
} from "../services/sft";

const REVIEWER_KEY = "studio.sft.reviewer";
const pct = (value: number | null | undefined) => (value === null || value === undefined ? "—" : `${Math.round(value * 100)}%`);
const message = (e: unknown, fallback: string) => (e instanceof Error ? e.message : fallback);
const SPLIT_LABEL: Record<SftSplit, string> = { train: "Train", validation: "Validation", test: "Final test", excluded: "Excluded" };

/** Step 15 Phase D: reviewed source-grounded Q&A examples, split by manual family. */
export function QaDataset({ modelsVersion }: { modelsVersion: number }) {
  const [plan, setPlan] = useState<SftPlan | null>(null);
  const [summary, setSummary] = useState<SftSummary | null>(null);
  const [examples, setExamples] = useState<SftExample[]>([]);
  const [files, setFiles] = useState<SftDraftFile[]>([]);
  const [versions, setVersions] = useState<SftVersion[]>([]);
  const [reviewer, setReviewer] = useState(() => localStorage.getItem(REVIEWER_KEY) ?? "");
  const [error, setError] = useState("");
  const [notice, setNotice] = useState("");
  const [loading, setLoading] = useState(true);
  const reload = useCallback(async (signal?: AbortSignal) => {
    const [p, s, e, f, v] = await Promise.all([getSplitPlan(signal), getSftSummary(signal), listExamples(signal), listDraftFiles(signal), listVersions(signal)]);
    setPlan(p); setSummary(s); setExamples(e); setFiles(f); setVersions(v);
  }, []);
  useEffect(() => {
    const controller = new AbortController();
    void reload(controller.signal).catch((e: unknown) => { if (!controller.signal.aborted) setError(message(e, "Could not load the Q&A dataset.")); })
      .finally(() => { if (!controller.signal.aborted) setLoading(false); });
    return () => controller.abort();
  }, [reload]);
  useEffect(() => { localStorage.setItem(REVIEWER_KEY, reviewer); }, [reviewer]);
  const refreshSummary = () => void Promise.all([getSftSummary(), getSplitPlan()]).then(([s, p]) => { setSummary(s); setPlan(p); }).catch(() => undefined);
  const replace = (updated: SftExample) => { setExamples((all) => all.map((e) => (e.id === updated.id ? updated : e))); refreshSummary(); };

  return <section className="card training-runtime" aria-label="Reviewed Q&A dataset">
    <div className="card-heading"><div><span className="eyebrow">PHASE D · REVIEWED Q&A DATASET</span><h2>Questions, excerpts and checked answers</h2></div><ClipboardCheck size={22}/></div>
    <p>Each example pairs a verbatim manual excerpt with a Bangla question and the answer the model should learn. Drafted examples are not trusted: you approve, fix or reject each one. Splits follow manual families, so the reserved final-test sections never reach training.</p>
    {error && <p className="error-banner" role="alert">{error}</p>}{notice && <p className="notice" role="status">{notice}</p>}
    {loading && <p role="status">Loading the Q&A dataset…</p>}
    <label className="sft-reviewer">Reviewer name<input value={reviewer} maxLength={120} placeholder="Recorded with each approval" onChange={(e) => setReviewer(e.target.value)}/></label>
    {summary && <Progress summary={summary}/>}
    {plan && <SplitPlan plan={plan} reviewer={reviewer} onSaved={(p) => { setPlan(p); refreshSummary(); void listExamples().then(setExamples); }} onError={setError}/>}
    <DraftFiles files={files} onImported={(text) => { setNotice(text); void reload().catch(() => undefined); }} onError={setError}/>
    {!loading && <Review examples={examples} reviewer={reviewer} onChanged={replace} onError={setError} modelsVersion={modelsVersion}/>}
    <Publish versions={versions} reviewer={reviewer} summary={summary} onPublished={(v) => { setVersions((all) => [v, ...all]); setNotice(`Published dataset version ${v.version}.`); }} onError={setError}/>
  </section>;
}

function Progress({ summary }: { summary: SftSummary }) {
  const [low, high] = summary.target.train;
  const [minShare, maxShare] = summary.target.insufficientShare;
  return <div className="inference-table-wrap"><table className="inference-table sft-progress">
    <caption>Approved examples · pilot target {low}–{high} training examples with {pct(minShare)}–{pct(maxShare)} insufficient-evidence</caption>
    <thead><tr><th>Split</th><th>Approved</th><th>Insufficient share</th><th>Waiting for review</th><th>Rejected</th></tr></thead>
    <tbody>{(["train", "validation", "test"] as const).map((split) => {
      const s = summary.splits[split];
      const share = s.insufficientShare;
      return <tr key={split}><th>{SPLIT_LABEL[split]}</th>
        <td className={split === "train" ? (s.approved >= low ? "bakeoff-pass" : undefined) : undefined}>{s.approved}{split === "train" ? ` / ${low}` : ""}</td>
        <td className={share === null ? undefined : share >= minShare && share <= maxShare ? "bakeoff-pass" : "bakeoff-fail"}>{pct(share)}</td>
        <td>{s.draft}</td><td>{s.rejected}</td></tr>;
    })}</tbody>
  </table></div>;
}

function SplitPlan({ plan, reviewer, onSaved, onError }: { plan: SftPlan; reviewer: string; onSaved: (p: SftPlan) => void; onError: (e: string) => void }) {
  const [draft, setDraft] = useState<Record<string, SftSplit>>({});
  const [busy, setBusy] = useState(false);
  const split = (family: string, current: SftSplit) => draft[family] ?? current;
  const changed = Object.keys(draft).length > 0;
  async function save(confirm: boolean) {
    setBusy(true); onError("");
    try {
      const assignments = Object.fromEntries(plan.families.map((f) => [f.family, split(f.family, f.split)]));
      onSaved(await saveSplitPlan(assignments, confirm, reviewer)); setDraft({});
    } catch (e) { onError(message(e, "Could not save the split plan.")); }
    finally { setBusy(false); }
  }
  const special = plan.families.filter((f) => split(f.family, f.split) !== "train");
  return <details className="sft-plan">
    <summary><strong>Family split plan</strong> · {plan.confirmed ? `confirmed by ${plan.confirmed.by} on ${plan.confirmed.at.slice(0, 10)}` : "proposed, not confirmed yet"} · {special.map((f) => `${f.family} → ${SPLIT_LABEL[split(f.family, f.split)]}`).join(", ")}; all other families train.</summary>
    <p className="dataset-caption">Keep related sections in the same split. Changing the plan after training starts means earlier versions used different splits.</p>
    <div className="inference-table-wrap sft-plan-table"><table className="inference-table">
      <thead><tr><th>Family</th><th>Source</th><th>Split</th><th>Approved</th><th>Drafts</th></tr></thead>
      <tbody>{plan.families.map((f) => <tr key={f.family}><th>{f.family}</th><td>{f.file}</td>
        <td><select aria-label={`Split for ${f.family}`} value={split(f.family, f.split)} onChange={(e) => setDraft({ ...draft, [f.family]: e.target.value as SftSplit })}>
          {(Object.keys(SPLIT_LABEL) as SftSplit[]).map((s) => <option key={s} value={s}>{SPLIT_LABEL[s]}{s === f.proposed ? " (proposed)" : ""}</option>)}</select></td>
        <td>{f.examples.approved}</td><td>{f.examples.draft}</td></tr>)}</tbody>
    </table></div>
    <div className="training-actions">
      <button className="secondary" disabled={busy || !changed} onClick={() => void save(false)}>Save changes</button>
      <button className="primary" disabled={busy || !reviewer.trim()} onClick={() => void save(true)}>{changed ? "Save and confirm" : "Confirm this plan"}</button>
      {!reviewer.trim() && <span className="dataset-caption">Enter your reviewer name to confirm.</span>}
    </div>
  </details>;
}

function DraftFiles({ files, onImported, onError }: { files: SftDraftFile[]; onImported: (text: string) => void; onError: (e: string) => void }) {
  const [busy, setBusy] = useState("");
  const [problems, setProblems] = useState<{ line: number; error: string }[]>([]);
  async function run(file: string) {
    setBusy(file); onError(""); setProblems([]);
    try {
      const result = await importDraftFile(file);
      setProblems(result.problems);
      onImported(`${file}: ${result.created} new draft(s), ${result.duplicates} already present${result.problems.length ? `, ${result.problems.length} rejected (see below)` : ""}.`);
    } catch (e) { onError(message(e, "Import failed.")); }
    finally { setBusy(""); }
  }
  return <div className="sft-drafts">
    <h3>Draft files</h3>
    {!files.length ? <p className="dataset-caption">No draft files. Put JSONL drafts in the data/sft-drafts folder.</p>
      : <ul>{files.map((f) => <li key={f.file}><span>{f.file} · {f.drafts} drafts · {f.imported} imported</span>
        <button className="secondary" disabled={!!busy} onClick={() => void run(f.file)}>{busy === f.file ? "Importing…" : f.imported ? "Import again (skips duplicates)" : "Import"}</button></li>)}</ul>}
    {!!problems.length && <details open><summary className="basejob-error">{problems.length} draft(s) rejected</summary>
      <ul className="dataset-caption">{problems.slice(0, 50).map((p) => <li key={p.line}>Line {p.line}: {p.error}</li>)}</ul></details>}
  </div>;
}

type Filter = { status: "draft" | "approved" | "rejected" | "all"; split: SftSplit | "all"; kind: "all" | "answered" | "insufficient" };

function Review({ examples, reviewer, onChanged, onError, modelsVersion }: { examples: SftExample[]; reviewer: string; onChanged: (e: SftExample) => void; onError: (e: string) => void; modelsVersion: number }) {
  const [filter, setFilter] = useState<Filter>({ status: "draft", split: "all", kind: "all" });
  const [index, setIndex] = useState(0);
  const shown = useMemo(() => examples.filter((e) => (filter.status === "all" || e.status === filter.status)
    && (filter.split === "all" || e.split === filter.split) && (filter.kind === "all" || e.kind === filter.kind)), [examples, filter]);
  const current = shown[Math.min(index, Math.max(0, shown.length - 1))];
  const update = (next: Partial<Filter>) => { setFilter({ ...filter, ...next }); setIndex(0); };
  return <div className="sft-review">
    <h3>Review</h3>
    <div className="bakeoff-toolbar">
      <label>Status<select aria-label="Status filter" value={filter.status} onChange={(e) => update({ status: e.target.value as Filter["status"] })}><option value="draft">Waiting for review</option><option value="approved">Approved</option><option value="rejected">Rejected</option><option value="all">All</option></select></label>
      <label>Split<select aria-label="Split filter" value={filter.split} onChange={(e) => update({ split: e.target.value as Filter["split"] })}><option value="all">All</option><option value="train">Train</option><option value="validation">Validation</option><option value="test">Final test</option></select></label>
      <label>Kind<select aria-label="Kind filter" value={filter.kind} onChange={(e) => update({ kind: e.target.value as Filter["kind"] })}><option value="all">All</option><option value="answered">Answered</option><option value="insufficient">Insufficient evidence</option></select></label>
      <button className="secondary" disabled={index <= 0} onClick={() => setIndex(index - 1)}><ChevronLeft size={14}/> Previous</button>
      <span>{shown.length ? `${Math.min(index, shown.length - 1) + 1} of ${shown.length}` : "0 of 0"}</span>
      <button className="secondary" disabled={index >= shown.length - 1} onClick={() => setIndex(index + 1)}>Next <ChevronRight size={14}/></button>
    </div>
    {!shown.length ? <p>{examples.length ? "No examples match these filters." : "No examples yet. Import a draft file above."}</p>
      : <Editor key={`${current.id}:${current.revision}`} example={current} reviewer={reviewer} modelsVersion={modelsVersion} onError={onError}
        onChanged={(updated, advance) => { onChanged(updated); if (advance && filter.status === "draft") setIndex(index); else if (advance) setIndex(Math.min(index + 1, shown.length - 1)); }}/>}
  </div>;
}

const editable = (e: SftExample): SftEditable => ({ kind: e.kind, question: e.question, excerpt: e.excerpt, answer: e.answer, clauses: e.clauses, sourceLabel: e.sourceLabel });

function Editor({ example, reviewer, modelsVersion, onChanged, onError }: { example: SftExample; reviewer: string; modelsVersion: number; onChanged: (e: SftExample, advance: boolean) => void; onError: (e: string) => void }) {
  const [form, setForm] = useState<SftEditable>(editable(example));
  const [clauseText, setClauseText] = useState(example.clauses.join(", "));
  const [notes, setNotes] = useState("");
  const [busy, setBusy] = useState(false);
  const values = { ...form, clauses: parseClauses(clauseText) };
  const changes = changedFields(editable(example), values);
  const dirty = Object.keys(changes).length > 0;
  async function act(kind: "save" | "approve" | "reject" | "reopen") {
    setBusy(true); onError("");
    try {
      let updated = example;
      if (dirty) updated = await editExample(example.id, example.revision, changes);
      if (kind !== "save") updated = await reviewExample(updated.id, updated.revision, kind, reviewer, notes);
      onChanged(updated, kind === "approve" || kind === "reject");
    } catch (e) { onError(message(e, "Could not save the example.")); }
    finally { setBusy(false); }
  }
  const last = example.reviews[example.reviews.length - 1];
  return <article className="sft-example">
    <p className="dataset-caption"><span className="pill">{example.kind === "insufficient" ? "insufficient evidence" : "answered"}</span> {example.family} → {example.split ? SPLIT_LABEL[example.split] : "?"} · {example.status}{last ? ` (${last.decision} by ${last.by ?? "edit"})` : ""} · drafted by {example.draftedBy}{example.edited ? " · edited by reviewer" : ""}</p>
    {!!example.checks.errors.length && <ul className="basejob-error">{example.checks.errors.map((c) => <li key={c}>{c}</li>)}</ul>}
    {!!example.checks.warnings.length && <ul className="sft-warnings">{example.checks.warnings.map((c) => <li key={c}>{c}</li>)}</ul>}
    <label>Question<textarea rows={2} value={form.question} onChange={(e) => setForm({ ...form, question: e.target.value })}/></label>
    <label>Answer the model should give<textarea rows={4} value={form.answer} onChange={(e) => setForm({ ...form, answer: e.target.value })}/></label>
    <div className="sft-row">
      <label>Kind<select value={form.kind} onChange={(e) => setForm({ ...form, kind: e.target.value as SftEditable["kind"] })}><option value="answered">Answered from the excerpt</option><option value="insufficient">Excerpt lacks the answer</option></select></label>
      <label>Cited clauses<input value={clauseText} placeholder="7.5.2" onChange={(e) => setClauseText(e.target.value)}/></label>
      <label>Source label<input value={form.sourceLabel} onChange={(e) => setForm({ ...form, sourceLabel: e.target.value })}/></label>
    </div>
    <details><summary>Source excerpt ({form.excerpt.length.toLocaleString()} characters, must stay verbatim from the manual)</summary>
      <textarea className="sft-excerpt" rows={12} value={form.excerpt} onChange={(e) => setForm({ ...form, excerpt: e.target.value })}/></details>
    {example.edited && <details><summary>Original draft</summary><p className="dataset-caption">Q: {example.draft.question}</p><p className="dataset-caption">A: {example.draft.answer}</p></details>}
    <label>Review notes (optional)<input value={notes} maxLength={2000} onChange={(e) => setNotes(e.target.value)}/></label>
    <div className="training-actions">
      <button className="primary" disabled={busy || !reviewer.trim()} onClick={() => void act("approve")}>{dirty ? "Save and approve" : "Approve"}</button>
      <button className="secondary" disabled={busy || !dirty} onClick={() => void act("save")}>Save edits</button>
      {example.status !== "rejected" && <button className="text-button" disabled={busy || !reviewer.trim()} onClick={() => void act("reject")}>Reject</button>}
      {example.status !== "draft" && <button className="text-button" disabled={busy || !reviewer.trim()} onClick={() => void act("reopen")}>Back to review</button>}
      {!reviewer.trim() && <span className="dataset-caption">Enter your reviewer name above to approve or reject.</span>}
    </div>
    <TokenPreview exampleId={example.id} modelsVersion={modelsVersion}/>
  </article>;
}

function TokenPreview({ exampleId, modelsVersion }: { exampleId: string; modelsVersion: number }) {
  const [models, setModels] = useState<BaseModel[]>([]);
  const [model, setModel] = useState("");
  const [result, setResult] = useState<SftPreview | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  useEffect(() => {
    const controller = new AbortController();
    void listBaseModels(controller.signal).then((all) => { setModels(all); setModel((m) => m || all[0]?.id || ""); }).catch(() => undefined);
    return () => controller.abort();
  }, [modelsVersion]);
  if (!models.length) return <p className="dataset-caption">Import a base model to preview how its chat template tokenizes this example.</p>;
  async function run(allApproved: boolean) {
    setBusy(true); setError("");
    try { setResult(await previewTokens(model, 2048, allApproved ? undefined : exampleId, allApproved)); }
    catch (e) { setError(message(e, "Preview failed.")); }
    finally { setBusy(false); }
  }
  const preview = result?.preview;
  return <details className="sft-preview">
    <summary>Token preview with a base model's chat template</summary>
    <div className="bakeoff-toolbar">
      <label>Base<select aria-label="Base model for preview" value={model} onChange={(e) => { setModel(e.target.value); setResult(null); }}>{models.map((m) => <option key={m.id} value={m.id}>{m.repoId}</option>)}</select></label>
      <button className="secondary" disabled={busy} onClick={() => void run(false)}>{busy ? "Tokenizing…" : "Preview this example"}</button>
      <button className="secondary" disabled={busy} onClick={() => void run(true)}>Check lengths of all approved</button>
    </div>
    {error && <p className="error-banner" role="alert">{error}</p>}
    {preview && "error" in preview && <p className="basejob-error">{preview.error}</p>}
    {preview && "tokens" in preview && <>
      <p className="dataset-caption">{preview.totalTokens} tokens · {preview.promptTokens} prompt tokens masked · {preview.supervisedTokens} answer tokens trained (highlighted), including the end-of-turn token</p>
      <div className="sft-tokens" aria-label="Tokens">{preview.tokens.map((t, i) => <span key={i} className={t.supervised ? "supervised" : undefined} title={`${t.id} ${t.piece}`}>{t.text}</span>)}</div>
    </>}
    {result?.lengths && <p className="dataset-caption">{result.lengths.count} approved example(s) fit in {result.maxLength} tokens · longest {result.lengths.max ?? "—"} · 95th percentile {result.lengths.p95 ?? "—"} · mean {result.lengths.mean ?? "—"}{result.lengths.rejected.length ? ` · ${result.lengths.rejected.length} rejected: ${result.lengths.rejected[0].error}` : ""}</p>}
  </details>;
}

function Publish({ versions, reviewer, summary, onPublished, onError }: { versions: SftVersion[]; reviewer: string; summary: SftSummary | null; onPublished: (v: SftVersion) => void; onError: (e: string) => void }) {
  const [note, setNote] = useState("");
  const [busy, setBusy] = useState(false);
  async function run() {
    setBusy(true); onError("");
    try { onPublished(await publishVersion(reviewer, note)); setNote(""); }
    catch (e) { onError(message(e, "Publishing failed.")); }
    finally { setBusy(false); }
  }
  const ready = summary?.planConfirmed && (summary.splits.train.approved ?? 0) > 0 && (summary.splits.validation.approved ?? 0) > 0;
  return <div className="sft-publish">
    <h3>Publish a dataset version</h3>
    <p className="dataset-caption">Writes every approved example to read-only train, validation and final-test files with hashes. Later edits never change a published version.</p>
    <div className="bakeoff-toolbar">
      <label>Note<input value={note} maxLength={2000} placeholder="What changed" onChange={(e) => setNote(e.target.value)}/></label>
      <button className="primary" disabled={busy || !ready || !reviewer.trim()} onClick={() => void run()}>Publish version {(versions[0]?.version ?? 0) + 1}</button>
    </div>
    {!ready && <p className="dataset-caption">Needs a confirmed split plan and at least one approved training and validation example.</p>}
    {versions.map((v) => <p key={v.id} className="dataset-caption">Version {v.version} · {v.createdAt.slice(0, 16).replace("T", " ")} · by {v.manifest.publishedBy} · train {v.manifest.splits.train.examples} ({pct(v.manifest.splits.train.insufficientShare)} insufficient), validation {v.manifest.splits.validation.examples}, final test {v.manifest.splits.test.examples}{v.manifest.note ? ` · ${v.manifest.note}` : ""}{v.manifest.warnings.length ? ` · ${v.manifest.warnings.join(" ")}` : ""}</p>)}
  </div>;
}
