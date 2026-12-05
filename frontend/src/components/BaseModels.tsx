import { useEffect, useState } from "react";
import { Boxes, Search } from "lucide-react";
import type { BaseModel, LicenseUsage } from "../types/baseModels";
import type { ImportJob, ModelLookup } from "../types/baseModelJobs";
import { confirmBaseModelLicense, deleteBaseModel, listBaseModels, verifyBaseModel } from "../services/baseModels";
import { formatBytes, isActive, lookupModel, SHORTLIST, startImport } from "../services/baseModelJobs";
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
  return <section className="card training-runtime" aria-label="Pretrained base models">
    <div className="card-heading"><div><span className="eyebrow">PRETRAINED BASES · FINE-TUNING</span><h2>Imported base models</h2></div><Boxes size={22}/></div>
    <p>Open-weight models pinned to an exact commit, hashed file by file and checked offline in the training runtime. Confirm each license before using a model.</p>
    <ImportForm models={models} jobs={jobs} onStarted={onJobsChanged}/>
    <JobList jobs={jobs} onChanged={onJobsChanged}/>
    {error && <p className="error-banner" role="alert">{error}</p>}{notice && <p className="notice" role="status">{notice}</p>}
    {loading && <p role="status">Loading base models…</p>}
    {!loading && !models.length && <p>No base models yet.</p>}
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
    <div className="lookup-chips" aria-label="Suggested models">Suggested:{SHORTLIST.map((id) => <button key={id} type="button" className="secondary" disabled={busy} onClick={() => void look(id)}>{id.split("/")[1]}</button>)}</div>
    {error && <p className="error-banner" role="alert">{error}</p>}
    {found && <div className="lookup-result" aria-label="Lookup result">
      <p><strong>{found.repoId}</strong> · latest commit <code>{found.revision.slice(0, 12)}</code>{found.lastModified && ` · updated ${found.lastModified.slice(0, 10)}`}</p>
      <p>{found.modelType ?? "unknown architecture"} · {found.parameters ? `${(found.parameters / 1e9).toFixed(2)}B parameters` : "parameters unknown"} · download {formatBytes(found.downloadBytes)} in {found.files} files · license {found.license.id}{found.license.link ? <> (<a href={found.license.link} target="_blank" rel="noreferrer">terms</a>)</> : null}</p>
      {!!found.problems.length && <ul className="basejob-error">{found.problems.map((p) => <li key={p}>{p}</li>)}</ul>}
      {imported ? <p>This commit is already imported.</p> : running ? <p>This commit is already being imported.</p>
        : <div className="training-actions"><button className="primary" disabled={busy || !found.supported} onClick={() => void start(found)}>Import this commit</button>
          <span className="dataset-caption">Downloads in the background and resumes after a dropped connection. You can leave this page.</span></div>}
    </div>}
  </div>;
}
