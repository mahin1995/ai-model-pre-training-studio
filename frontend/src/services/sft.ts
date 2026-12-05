import { request } from "./api";
import type { SftDraftFile, SftEditable, SftExample, SftImportResult, SftPlan, SftPreview, SftSplit, SftSummary, SftVersion } from "../types/sft";

const example = (id: string) => `/sft/examples/${encodeURIComponent(id)}`;

export const getSplitPlan = (signal?: AbortSignal) => request<SftPlan>("/sft/split-plan", { signal });
export const saveSplitPlan = (assignments: Record<string, SftSplit>, confirm: boolean, reviewer: string) =>
  request<SftPlan>("/sft/split-plan", { method: "PUT", body: JSON.stringify({ assignments, confirm, reviewer: reviewer || null }) });
export const getSftSummary = (signal?: AbortSignal) => request<SftSummary>("/sft/summary", { signal });
export const listDraftFiles = (signal?: AbortSignal) => request<SftDraftFile[]>("/sft/draft-files", { signal });
export const importDraftFile = (file: string) =>
  request<SftImportResult>(`/sft/draft-files/${encodeURIComponent(file)}/import`, { method: "POST" });
export const listExamples = (signal?: AbortSignal) => request<SftExample[]>("/sft/examples", { signal });
export const editExample = (id: string, revision: number, changes: Partial<SftEditable>) =>
  request<SftExample>(example(id), { method: "PATCH", body: JSON.stringify({ revision, ...changes }) });
export const reviewExample = (id: string, revision: number, decision: "approve" | "reject" | "reopen", reviewer: string, notes?: string) =>
  request<SftExample>(`${example(id)}/review`, { method: "POST", body: JSON.stringify({ revision, decision, reviewer, notes: notes || null }) });
export const listVersions = (signal?: AbortSignal) => request<SftVersion[]>("/sft/versions", { signal });
export const publishVersion = (reviewer: string, note: string) =>
  request<SftVersion>("/sft/versions", { method: "POST", body: JSON.stringify({ reviewer, note: note || null }) });
export const previewTokens = (baseModelId: string, maxLength: number, exampleId?: string, allApproved = false) =>
  request<SftPreview>("/sft/preview", {
    method: "POST", signal: AbortSignal.timeout(330000),
    body: JSON.stringify({ baseModelId, maxLength, exampleId: exampleId ?? null, allApproved }),
  });

/** Fields the reviewer changed compared with the stored example. */
export function changedFields(original: SftEditable, current: SftEditable): Partial<SftEditable> {
  const changes: Partial<SftEditable> = {};
  for (const key of ["kind", "question", "excerpt", "answer", "sourceLabel"] as const) {
    if (original[key] !== current[key]) (changes as Record<string, unknown>)[key] = current[key];
  }
  if (original.clauses.join("\n") !== current.clauses.join("\n")) changes.clauses = current.clauses;
  return changes;
}

/** "7.8, 7.5.2(5)" -> ["7.8", "7.5.2(5)"] */
export const parseClauses = (text: string) => text.split(",").map((c) => c.trim()).filter(Boolean);
