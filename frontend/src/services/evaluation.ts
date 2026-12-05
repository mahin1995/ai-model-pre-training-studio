import { request } from "./api";
import type { AskJob, BaseModelJob } from "../types/baseModelJobs";
import type { Comparison, FinalTest, Release, Threshold } from "../types/evaluation";

export const askModel = (body: { baseModelId: string | null; checkpointId: string | null; sourceLabel: string; excerpt: string; question: string; maxNewTokens: number }) =>
  request<AskJob>("/finetune/ask", { method: "POST", body: JSON.stringify(body) });
export const listFinalTests = (signal?: AbortSignal) =>
  request<{ thresholds: Record<string, Threshold>; finalTests: FinalTest[] }>("/finetune/final-tests", { signal });
export const openFinalTest = (body: { sftVersionId: string; baseModelId: string; checkpointIds: string[]; maxNewTokens: number; frozenBy: string; note: string | null; confirm: boolean }) =>
  request<{ finalTest: FinalTest; job: BaseModelJob }>("/finetune/final-tests", { method: "POST", body: JSON.stringify(body) });
export const getComparison = (runId: string, candidate: string, signal?: AbortSignal) =>
  request<Comparison>(`/evaluation-runs/${encodeURIComponent(runId)}/comparison?candidate=${encodeURIComponent(candidate)}`, { signal });
export const listReleases = (signal?: AbortSignal) => request<Release[]>("/releases", { signal });
export const createRelease = (body: { name: string; checkpointId: string; evaluationRuns: string[]; limitations: string; createdBy: string }) =>
  request<{ release: Release; job: BaseModelJob }>("/releases", { method: "POST", body: JSON.stringify(body) });
export const verifyRelease = (id: string) => request<BaseModelJob>(`/releases/${encodeURIComponent(id)}/verify`, { method: "POST" });
export const releaseReport = (id: string) => request<{ markdown: string }>(`/releases/${encodeURIComponent(id)}/report`);
export const deleteRelease = (id: string) => request<void>(`/releases/${encodeURIComponent(id)}`, { method: "DELETE" });
export const releaseDownloadUrl = (id: string) => `/api/releases/${encodeURIComponent(id)}/download`;

/** Bake-off key of a fine-tuned candidate; must match backend bakeoff.adapter_key. */
export const adapterKey = (repoId: string, runId: string, step: number) => `${repoId}+lora-${runId.slice(0, 8)}-s${step}`;

/** "+0.120 better" style text; rates are shown in percentage points. */
export function describeChange(change: number | null, better: boolean | null, rate = true): string {
  if (change === null) return "—";
  const value = rate ? `${change > 0 ? "+" : ""}${(change * 100).toFixed(1)} pts` : `${change > 0 ? "+" : ""}${change.toFixed(3)}`;
  return better === null ? value : `${value} (${better ? "better" : "worse"})`;
}

export function verdict(c: Comparison): string {
  if (!c.baseline) return "The zero-shot base is not in this run, so there is nothing to compare with.";
  const p = c.primary;
  if (p.change === null) return "Not enough results to compare yet.";
  const basis = p.measure === "reviewedCorrectRate" ? "reviewed answers" : "the automatic fact screen (review answers for a firmer result)";
  return `Fine-tuning ${p.better ? "beat" : "did not beat"} the zero-shot base on ${basis}: ${describeChange(p.change, p.better)}. Better on ${c.improved} measure${c.improved === 1 ? "" : "s"}, worse on ${c.worse}.`;
}

export const askJobs = (jobs: BaseModelJob[]) => jobs.filter((j): j is AskJob => j.kind === "ask");
