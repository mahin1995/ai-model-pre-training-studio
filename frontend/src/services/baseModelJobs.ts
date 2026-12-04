import { request } from "./api";
import type { BakeoffJob, BaseModelJob, ImportJob, JobProgress, ModelLookup, PromptSet } from "../types/baseModelJobs";

/** Small instruction models that fit a 12 GB GPU; the Step 15 shortlist. */
export const SHORTLIST = ["Qwen/Qwen3-1.7B", "Qwen/Qwen2.5-1.5B-Instruct", "Qwen/Qwen3-0.6B", "Qwen/Qwen3-4B-Instruct-2507"];

export const lookupModel = (repoId: string, signal?: AbortSignal) =>
  request<ModelLookup>(`/base-model-lookup?repoId=${encodeURIComponent(repoId.trim())}`, { signal });
export const listJobs = (signal?: AbortSignal) => request<BaseModelJob[]>("/base-model-jobs", { signal });
export const listPromptSets = (signal?: AbortSignal) => request<PromptSet[]>("/prompt-sets", { signal });
export const startImport = (repoId: string, revision: string) =>
  request<ImportJob>("/base-model-jobs/imports", { method: "POST", body: JSON.stringify({ repoId, revision }) });
export const startBakeoff = (promptSet: string, modelIds: string[], maxNewTokens: number, runId?: string) =>
  request<BakeoffJob>("/base-model-jobs/bakeoffs", {
    method: "POST", body: JSON.stringify({ promptSet, modelIds, maxNewTokens, runId: runId || null }),
  });
export const cancelJob = (id: string) => request<BaseModelJob>(`/base-model-jobs/${encodeURIComponent(id)}/cancel`, { method: "POST" });
export const retryJob = (id: string) => request<BaseModelJob>(`/base-model-jobs/${encodeURIComponent(id)}/retry`, { method: "POST" });

export const isActive = (job: BaseModelJob) => job.status === "queued" || job.status === "running";

export const formatBytes = (bytes: number) =>
  bytes >= 1024 ** 3 ? `${(bytes / 1024 ** 3).toFixed(2)} GiB` : `${(bytes / 1024 ** 2).toFixed(bytes >= 100 * 1024 ** 2 ? 0 : 1)} MiB`;

function formatDuration(seconds: number) {
  if (seconds < 90) return `${Math.max(1, Math.round(seconds))} s`;
  if (seconds < 5400) return `${Math.round(seconds / 60)} min`;
  return `${(seconds / 3600).toFixed(1)} h`;
}

/** Fraction done (0–1) or null when the stage has no measurable size. */
export function progressFraction(p: JobProgress): number | null {
  if (p.totalBytes && p.doneBytes !== undefined && (p.stage === "downloading" || p.stage === "waiting" || p.stage === "verifying"))
    return Math.min(1, p.doneBytes / p.totalBytes);
  if (p.itemsTotal && p.itemsDone !== undefined && p.models) return Math.min(1, ((p.modelIndex ?? 1) - 1 + p.itemsDone / p.itemsTotal) / p.models);
  return null;
}

const STAGES: Record<string, string> = {
  starting: "Starting", downloading: "Downloading", waiting: "Connection lost, waiting to resume", verifying: "Checking against the published hash",
  hashing: "Recording file hashes", "load-check": "Loading offline on the GPU to check it works", registering: "Registering",
  generating: "Generating answers", scoring: "Scoring answers", done: "Done",
};

/** One line describing where a job is, for the progress row. */
export function describeProgress(job: BaseModelJob): string {
  if (job.status === "queued") return job.kind === "bakeoff" ? "Queued: waits for other GPU jobs to finish" : "Queued";
  if (job.status !== "running") return "";
  const p = job.progress;
  const parts = [STAGES[p.stage ?? "starting"] ?? p.stage ?? ""];
  if (p.model) parts.push(`${p.model}${p.models && p.models > 1 ? ` (${p.modelIndex} of ${p.models})` : ""}`);
  if (p.file && p.stage !== "generating") parts.push(p.file);
  if (p.totalBytes && p.doneBytes !== undefined) parts.push(`${formatBytes(p.doneBytes)} of ${formatBytes(p.totalBytes)}`);
  if (p.itemsTotal) parts.push(`${p.itemsDone ?? 0} of ${p.itemsTotal} answers`);
  if (p.stage === "downloading" && p.bytesPerSecond) {
    parts.push(`${formatBytes(p.bytesPerSecond)}/s`);
    if (p.totalBytes && p.doneBytes !== undefined) parts.push(`about ${formatDuration((p.totalBytes - p.doneBytes) / p.bytesPerSecond)} left`);
  }
  if (p.note) parts.push(p.note);
  if (job.cancelRequested) parts.push("cancelling…");
  return parts.filter(Boolean).join(" · ");
}
