import { useEffect, useState } from "react";
import { Boxes, Plus, Search, X } from "lucide-react";
import type { BaseModel, LicenseUsage } from "../types/baseModels";
import type { ImportJob, ModelLookup } from "../types/baseModelJobs";
import { confirmBaseModelLicense, deleteBaseModel, listBaseModels, verifyBaseModel } from "../services/baseModels";
import { formatBytes, formatParameters, huggingFaceAccount, isActive, lookupModel, searchModels, startImport, SUGGESTIONS } from "../services/baseModelJobs";
import type { HuggingFaceAccount, ModelSearchResult, SearchSort } from "../types/baseModelJobs";
import { JobList } from "./BaseModelJobs";

const gib = (bytes: number) => `${(bytes / 1024 ** 3).toFixed(2)} GiB`;
const billions = (count?: number) => (count ? `${(count / 1e9).toFixed(2)}B parameters` : "parameters unknown");

type Props = { jobs: ImportJob[]; version: number; onJobsChanged: () => void; onModelsChanged: () => void };

/** Workspace-level pretrained bases for fine-tuning (Step 15): import, license, verify, delete. */
export function BaseModels({ jobs, version, onJobsChanged, onModelsChanged }: Props) {
  const [models, setModels] = useState<BaseModel[]>([]);
  const [usage, setUsage] = useState<Record<string, LicenseUsage>>({});
  const [read, setRead] = useState<Record<string, boolean>>({});
  const [busy, setBusy] = useState("");
  const [error, setError] = useState("");
  const [notice, setNotice] = useState("");
  const [loading, setLoading] = useState(true);
  const [adding, setAdding] = useState<boolean | null>(null);
  useEffect(() => {
    const controller = new AbortController();
    void listBaseModels(controller.signal).then(setModels)
      .catch((e: unknown) => { if (!controller.signal.aborted) setError(e instanceof Error ? e.message : "Could not load base models."); })
      .finally(() => { if (!controller.signal.aborted) setLoading(false); });
    return () => controller.abort();
  }, [version]);
  async function act(model: BaseModel, action: "confirm" | "verify" | "delete") {
    if (action === "delete" && !window.confirm(`Delete ${model.repoId} and its ${gib(model.totalBytes)} of files? Re-importing downloads it again.`)) return;
    setBusy(model.id); setError(""); setNotice("");
    try {
      if (action === "confirm") {
        const updated = await confirmBaseModelLicense(model.id, usage[model.id] ?? "personal-study");
        setModels((all) => all.map((m) => (m.id === model.id ? updated : m)));
        setNotice(`License confirmed for ${model.repoId}. It can now be used in a bake-off.`);
        onModelsChanged();
      } else if (action === "verify") {
        const result = await verifyBaseModel(model.id);
        setNotice(`${model.repoId}: all ${result.filesVerified} files match their recorded SHA-256.`);
      } else {
        await deleteBaseModel(model.id);
        setModels((all) => all.filter((m) => m.id !== model.id));
        setNotice(`${model.repoId} deleted.`);
        onModelsChanged();
      }
    } catch (e) { setError(e instanceof Error ? e.message : "Action failed."); }
    finally { setBusy(""); }
  }
  const open = adding ?? (!loading && !models.length);
  return <section className="card training-runtime" aria-label="Pretrained base models">
    <div className="card-heading"><div><span className="eyebrow">PRETRAINED BASES · FINE-TUNING</span><h2>Imported base models</h2></div><Boxes size={22}/></div>
    <p>Open-weight models pinned to an exact commit and checked file by file. Confirm each license before using a model.</p>
    {error && <p className="error-banner" role="alert">{error}</p>}{notice && <p className="notice" role="status">{notice}</p>}
    {loading && <p role="status">Loading base models…</p>}
    {!loading && !models.length && <p className="empty-hint">No base models yet. Import one to start: <strong>Qwen2.5-0.5B-Instruct</strong> (1 GB) is a quick first choice.</p>}
    {models.map((model) => <article key={model.id} className="card training-config-card">
      <div><h3>{model.repoId} <span className="pill">{model.licenseStatus === "confirmed" ? `license confirmed · ${model.licenseConfirmation?.usage}` : "license pending"}</span></h3>
        <p>Commit {model.revision.slice(0, 12)} · {model.architecture.modelType} · {billions(model.verification.parameters)} · {gib(model.totalBytes)} · {model.fileCount} files · context {model.architecture.maxPositionEmbeddings?.toLocaleString() ?? "?"} · license {model.license.id}{model.license.link ? <> · <a href={model.license.link} target="_blank" rel="noreferrer">terms</a></> : null}</p>
        <p className="dataset-caption">Offline load check: {model.verification.loaded ? `passed on ${model.verification.deviceName ?? model.verification.device}` : "not passed"}</p></div>
      <div className="training-actions">
        {model.licenseStatus === "pending" && <>
          <label>Use<select aria-label={`Usage for ${model.repoId}`} value={usage[model.id] ?? "personal-study"} onChange={(e) => setUsage({ ...usage, [model.id]: e.target.value as LicenseUsage })}><option value="personal-study">Personal study</option><option value="research">Research</option><option value="organization">Organization</option></select></label>
          <label><input type="checkbox" checked={!!read[model.id]} onChange={(e) => setRead({ ...read, [model.id]: e.target.checked })}/> I checked the {model.license.id} license allows this use</label>
          <button className="primary" disabled={!!busy || !read[model.id]} onClick={() => void act(model, "confirm")}>Confirm license</button></>}
        <button className="secondary" disabled={!!busy} onClick={() => void act(model, "verify")}>{busy === model.id ? "Working…" : "Verify files"}</button>
        <button className="text-button" disabled={!!busy} onClick={() => void act(model, "delete")}>Delete</button>
      </div>
    </article>)}
    <div className="import-panel">
      <div className="import-panel-head">
        <button type="button" className={open ? "secondary" : "primary"} aria-expanded={open} onClick={() => setAdding(!open)}>{open ? <X size={14}/> : <Plus size={14}/>} {open ? "Close import" : "Import a model"}</button>
        {!open && jobs.some(isActive) && <span className="dataset-caption">Download in progress below.</span>}
      </div>
      {open && <ImportForm models={models} jobs={jobs} onStarted={onJobsChanged}/>}
      <JobList jobs={jobs} onChanged={onJobsChanged} label="import history"/>
    </div>
  </section>;
}

/** Look up a Hugging Face model's current commit, license and size, then queue a pinned import. */
function ImportForm({ models, jobs, onStarted }: { models: BaseModel[]; jobs: ImportJob[]; onStarted: () => void }) {
  const [repoId, setRepoId] = useState("");
  const [found, setFound] = useState<ModelLookup | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  async function look(id = repoId) {
    if (!id.trim()) return;
    setRepoId(id); setBusy(true); setError(""); setFound(null);
    try { setFound(await lookupModel(id)); }
    catch (e) { setError(e instanceof Error ? e.message : "Lookup failed."); }
    finally { setBusy(false); }
  }
  async function start(lookup: ModelLookup) {
    setBusy(true); setError("");
    try { await startImport(lookup.repoId, lookup.revision); setFound(null); setRepoId(""); onStarted(); }
    catch (e) { setError(e instanceof Error ? e.message : "Could not start the import."); }
    finally { setBusy(false); }
  }
  const imported = found && models.some((m) => m.repoId === found.repoId && m.revision === found.revision);
  const running = found && jobs.some((j) => isActive(j) && j.request.repoId === found.repoId && j.request.revision === found.revision);
  return <div>
    <form className="lookup-form" onSubmit={(e) => { e.preventDefault(); void look(); }}>
      <label>Hugging Face model<input value={repoId} placeholder="owner/model, e.g. Qwen/Qwen3-1.7B" maxLength={200} onChange={(e) => { setRepoId(e.target.value); setFound(null); }}/></label>
      <button className="secondary" type="submit" disabled={busy || !repoId.trim()}><Search size={14}/> {busy && !found ? "Looking up…" : "Look up"}</button>
    </form>
    <TokenStatus/>
    <div className="lookup-chips" aria-label="Suggested models">Suggested:{SUGGESTIONS.map((m) => <button key={m.repoId} type="button" className="secondary" title={`${m.repoId} · ${m.note}`} disabled={busy} onClick={() => void look(m.repoId)}>{m.repoId.split("/")[1]}{m.gated ? " 🔒" : ""}</button>)}</div>
    <details className="hf-suggestions"><summary>What the suggestions are</summary><ul>{SUGGESTIONS.map((m) => <li key={m.repoId}><code>{m.repoId}</code> · {m.note}{m.gated ? " · gated: needs HF_TOKEN and accepting the license on Hugging Face" : ""}</li>)}</ul></details>
    <Browse busy={busy} onPick={(id) => void look(id)}/>
    {error && <p className="error-banner" role="alert">{error}</p>}
    {found && <div className="lookup-result" aria-label="Lookup result">
      <p><strong>{found.repoId}</strong> · latest commit <code>{found.revision.slice(0, 12)}</code>{found.lastModified && ` · updated ${found.lastModified.slice(0, 10)}`}</p>
      <p>{found.modelType ?? "unknown architecture"} · {found.parameters ? `${(found.parameters / 1e9).toFixed(2)}B parameters` : "parameters unknown"} · download {formatBytes(found.downloadBytes)} in {found.files} files · license {found.license.id}{found.license.link ? <> (<a href={found.license.link} target="_blank" rel="noreferrer">terms</a>)</> : null}</p>
      {found.access === "granted" && <p className="dataset-caption">Gated model: your Hugging Face account has access.</p>}
      {!!found.problems.length && <ul className="basejob-error">{found.problems.map((p) => <li key={p}>{p}</li>)}</ul>}
      {imported ? <p>This commit is already imported.</p> : running ? <p>This commit is already being imported.</p>
        : <div className="training-actions"><button className="primary" disabled={busy || !found.supported} onClick={() => void start(found)}>Import this commit</button>
          <span className="dataset-caption">Downloads in the background and resumes after a dropped connection. You can leave this page.</span></div>}
    </div>}
  </div>;
}

function TokenStatus() {
  const [account, setAccount] = useState<HuggingFaceAccount | null>(null);
  useEffect(() => {
    const controller = new AbortController();
    void huggingFaceAccount(controller.signal).then(setAccount).catch(() => undefined);
    return () => controller.abort();
  }, []);
  if (!account) return null;
  return <p className={account.error ? "basejob-error" : "dataset-caption"}>
    {account.error ?? (account.tokenConfigured
      ? `Hugging Face token: signed in as ${account.user}. Gated models work once you accept their license on huggingface.co.`
      : "No Hugging Face token: public models only. For gated models (🔒) put HF_TOKEN=<read token> in the .env file and restart the server.")}
  </p>;
}

const SIZES = ["1B", "2B", "3B", "4B", "8B", ""];

function Browse({ busy, onPick }: { busy: boolean; onPick: (repoId: string) => void }) {
  const [q, setQ] = useState("");
  const [maxParameters, setMaxParameters] = useState("3B");
  const [sort, setSort] = useState<SearchSort>("downloads");
  const [bangla, setBangla] = useState(false);
  const [results, setResults] = useState<ModelSearchResult[] | null>(null);
  const [supportedOnly, setSupportedOnly] = useState(true);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  async function run() {
    setLoading(true); setError("");
    try { setResults(await searchModels({ q, maxParameters, sort, bangla })); }
    catch (e) { setError(e instanceof Error ? e.message : "Search failed."); }
    finally { setLoading(false); }
  }
  const shown = (results ?? []).filter((r) => !supportedOnly || r.supported);
  return <details className="hf-browse">
    <summary><strong>Browse Hugging Face</strong> · text-generation models, searched live</summary>
    <form className="bakeoff-toolbar" onSubmit={(e) => { e.preventDefault(); void run(); }}>
      <label>Search<input value={q} maxLength={100} placeholder="qwen, gemma, bangla…" onChange={(e) => setQ(e.target.value)}/></label>
      <label>Size<select value={maxParameters} onChange={(e) => setMaxParameters(e.target.value)}>{SIZES.map((s) => <option key={s} value={s}>{s ? `up to ${s}` : "any size"}</option>)}</select></label>
      <label>Sort<select value={sort} onChange={(e) => setSort(e.target.value as SearchSort)}><option value="downloads">Most downloaded</option><option value="likes">Most liked</option><option value="trending">Trending</option><option value="recent">Recently updated</option></select></label>
      <label className="bakeoff-check"><input type="checkbox" checked={bangla} onChange={(e) => setBangla(e.target.checked)}/>Tagged Bengali</label>
      <label className="bakeoff-check"><input type="checkbox" checked={supportedOnly} onChange={(e) => setSupportedOnly(e.target.checked)}/>Importable only</label>
      <button className="secondary" type="submit" disabled={loading}><Search size={14}/> {loading ? "Searching…" : "Search"}</button>
    </form>
    {error && <p className="error-banner" role="alert">{error}</p>}
    {results && <p className="dataset-caption">{shown.length} of {results.length} results shown. Parameter counts come from the safetensors metadata; up to about 2.5B fits LoRA on a 12 GB GPU. Many community models are fine-tunes of unknown quality: prefer official ones and check the license.</p>}
    {shown.length > 0 && <div className="inference-table-wrap"><table className="inference-table">
      <thead><tr><th>Model</th><th>Size</th><th>Type</th><th>License</th><th>Downloads</th><th></th></tr></thead>
      <tbody>{shown.map((r) => <tr key={r.repoId}>
        <td><a href={`https://huggingface.co/${r.repoId}`} target="_blank" rel="noreferrer">{r.repoId}</a>{r.gated ? " 🔒" : ""}{r.problems.length ? <div className="basejob-error">{r.problems.join(" ")}</div> : null}</td>
        <td>{formatParameters(r.parameters)}</td><td>{r.modelType ?? "—"}</td><td>{r.license ?? "—"}</td><td>{r.downloads?.toLocaleString() ?? "—"}</td>
        <td><button className="secondary" disabled={busy || !r.supported} onClick={() => onPick(r.repoId)}>Look up</button></td>
      </tr>)}</tbody>
    </table></div>}
  </details>;
}
