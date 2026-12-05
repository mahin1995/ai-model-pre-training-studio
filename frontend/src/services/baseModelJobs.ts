import { request } from "./api";
import type { BakeoffJob, BaseModelJob, HuggingFaceAccount, ImportJob, JobProgress, ModelLookup, ModelSearchResult, PromptSet, SearchSort } from "../types/baseModelJobs";

/** Small instruction models checked on Hugging Face (2026-12-05): safetensors, supported architecture, bf16 sizes. */
export const SUGGESTIONS: { repoId: string; note: string; gated: boolean }[] = [
  { repoId: "Qwen/Qwen3-0.6B", note: "0.75B · 1.4 GiB · Apache-2.0 · fastest", gated: false },
  { repoId: "Qwen/Qwen2.5-0.5B-Instruct", note: "0.5B · 1 GiB · Apache-2.0", gated: false },
  { repoId: "Qwen/Qwen2.5-1.5B-Instruct", note: "1.5B · 2.9 GiB · Apache-2.0", gated: false },
  { repoId: "Qwen/Qwen3-1.7B", note: "2.0B · 3.8 GiB · Apache-2.0 · main candidate", gated: false },
  { repoId: "google/gemma-3-1b-it", note: "1.0B · 1.9 GiB · Gemma terms · broad multilingual", gated: true },
  { repoId: "meta-llama/Llama-3.2-1B-Instruct", note: "1.2B · 2.3 GiB · Llama 3.2 license", gated: true },
  { repoId: "google/gemma-2-2b-it", note: "2.6B · 4.9 GiB · Gemma terms · largest that fits LoRA", gated: true },
];
export const SHORTLIST = SUGGESTIONS.map((s) => s.repoId);

export const huggingFaceAccount = (signal?: AbortSignal) => request<HuggingFaceAccount>("/hugging-face", { signal });
export function searchModels(options: { q: string; maxParameters: string; sort: SearchSort; bangla: boolean }, signal?: AbortSignal) {
  const params = new URLSearchParams({ q: options.q, sort: options.sort, bangla: String(options.bangla), limit: "30" });
  if (options.maxParameters) params.set("maxParameters", options.maxParameters);
  return request<ModelSearchResult[]>(`/base-model-search?${params}`, { signal, ...(signal ? {} : { signal: AbortSignal.timeout(60000) }) });
}

/** "1.54B" / "494M" */
export const formatParameters = (n: number | null) => (n === null ? "—" : n >= 1e9 ? `${(n / 1e9).toFixed(2)}B` : `${Math.round(n / 1e6)}M`);

export const lookupModel = (repoId: string, signal?: AbortSignal) =>
  request<ModelLookup>(`/base-model-lookup?repoId=${encodeURIComponent(repoId.trim())}`, { signal });
export const listJobs = (signal?: AbortSignal) => request<BaseModelJob[]>("/base-model-jobs", { signal });
export const listPromptSets = (signal?: AbortSignal) => request<PromptSet[]>("/prompt-sets", { signal });
/** Upload the text of a prompt-set JSON file. The server checks it and saves it as a new <name>-v<N>.json. */
export const uploadPromptSet = (text: string) =>
  request<PromptSet & { unverifiedExcerpts: number }>("/prompt-sets", { method: "POST", body: text, signal: AbortSignal.timeout(120000) });
export const deletePromptSet = (file: string) => request<{ deleted: boolean }>(`/prompt-sets/${encodeURIComponent(file)}`, { method: "DELETE" });
export const PROMPT_SET_EXAMPLE_URL = "/api/prompt-sets/example";
export const startImport = (repoId: string, revision: string) =>
  request<ImportJob>("/base-model-jobs/imports", { method: "POST", body: JSON.stringify({ repoId, revision }) });
export const startBakeoff = (promptSet: string, modelIds: string[], maxNewTokens: number, runId?: string, adapterIds: string[] = []) =>
  request<BakeoffJob>("/base-model-jobs/bakeoffs", {
    method: "POST", body: JSON.stringify({ promptSet, modelIds, adapterIds, maxNewTokens, runId: runId || null }),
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
  generating: "Generating answers", scoring: "Scoring answers", samples: "Generating recorded sample answers", packaging: "Writing the package", done: "Done",
};

/** One line describing where a job is, for the progress row. */
export function describeProgress(job: BaseModelJob): string {
  if (job.status === "queued") return job.kind === "import" ? "Queued" : "Queued: waits for other GPU jobs to finish";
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
