import { useState } from "react";
import type { BaseModelJob } from "../types/baseModelJobs";
import { cancelJob, describeProgress, isActive, progressFraction, retryJob } from "../services/baseModelJobs";

const title = (job: BaseModelJob) => (job.kind === "import"
  ? `Import ${job.request.repoId} @ ${job.request.revision.slice(0, 12)}`
  : `Bake-off · ${job.request.promptSet} · ${job.request.modelIds.length} model(s)${job.request.runId ? ` · added to ${job.request.runId}` : ""}`);

function outcome(job: BaseModelJob) {
  if (job.status === "cancelled") return job.kind === "import" ? "Cancelled. The partial download was removed." : "Cancelled.";
  if (job.status === "failed") return job.error ?? "Failed.";
  if (job.kind === "import") return "Imported. Confirm its license below before using it.";
  const failed = job.result?.models.filter((m) => m.error) ?? [];
  return `Run ${job.result?.runId} is ready below${failed.length ? `; ${failed.map((m) => m.repoId).join(", ")} failed` : ""}.`;
}

/** Live list of import or bake-off jobs with progress, Cancel and Retry. */
export function JobList({ jobs, onChanged, recent = 3 }: { jobs: BaseModelJob[]; onChanged: () => void; recent?: number }) {
  const [busy, setBusy] = useState("");
  const [error, setError] = useState("");
  const shown = [...jobs.filter(isActive), ...jobs.filter((j) => !isActive(j)).slice(0, recent)];
  if (!shown.length) return null;
  async function act(job: BaseModelJob, action: "cancel" | "retry") {
    if (action === "cancel" && job.kind === "import" && job.status === "running"
      && !window.confirm("Cancel this import? The partial download is deleted. (If the connection drops instead, the import fails and Retry resumes it.)")) return;
    setBusy(job.id); setError("");
    try { await (action === "cancel" ? cancelJob(job.id) : retryJob(job.id)); onChanged(); }
    catch (e) { setError(e instanceof Error ? e.message : "Action failed."); }
    finally { setBusy(""); }
  }
  return <div className="basejob-list" aria-label="Jobs">
    {error && <p className="error-banner" role="alert">{error}</p>}
    {shown.map((job) => {
      const fraction = progressFraction(job.progress);
      return <div key={job.id} className={`basejob ${job.status}`}>
        <div className="basejob-head"><strong>{title(job)}</strong><span className="pill">{job.status}</span></div>
        {isActive(job) ? <div role="status">
          <p>{describeProgress(job)}</p>
          {job.status === "running" && <progress aria-label={`${title(job)} progress`} {...(fraction === null ? {} : { value: fraction, max: 1 })}/>}
        </div> : <p className={job.status === "completed" ? "dataset-caption" : "basejob-error"}>{outcome(job)}</p>}
        <div className="training-actions">
          {isActive(job) && <button className="text-button" disabled={busy === job.id || job.cancelRequested} onClick={() => void act(job, "cancel")}>Cancel</button>}
          {(job.status === "failed" || job.status === "cancelled") && <button className="secondary" disabled={busy === job.id} onClick={() => void act(job, "retry")}>{job.kind === "import" && job.status === "failed" ? "Retry (resumes download)" : "Retry"}</button>}
        </div>
      </div>;
    })}
  </div>;
}
