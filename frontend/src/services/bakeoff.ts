import { request } from "./api";
import type { BakeoffRun, BakeoffRunSummary, Review, ReviewSummary } from "../types/bakeoff";

const path = (run: string) => `/bakeoffs/${encodeURIComponent(run)}`;
export const listBakeoffs = (signal?: AbortSignal) => request<BakeoffRunSummary[]>("/bakeoffs", { signal });
export const getBakeoff = (run: string, signal?: AbortSignal) => request<BakeoffRun>(path(run), { signal });
export const saveReview = (run: string, repoId: string, itemId: string, review: Review) =>
  request<{ review: Review; summary: ReviewSummary }>(`${path(run)}/reviews`, {
    method: "PUT",
    body: JSON.stringify({ repoId, itemId, correct: review.correct, clauseSupported: review.clauseSupported, banglaQuality: review.banglaQuality, notes: review.notes || null }),
  });

/** Proposed Step 15 Phase C thresholds; the project owner still has to confirm them. */
export const THRESHOLDS = {
  allFactsRate: { min: 0.85 },
  citationRate: { min: 0.9 },
  abstainRate: { min: 0.9 },
  falseAbstainRate: { max: 0.05 },
  banglaMajorityRate: { min: 0.95 },
  correctRate: { min: 0.9 },
  unsupportedCitations: { max: 0 },
} as const;

export function meetsThreshold(key: keyof typeof THRESHOLDS, value: number | null | undefined): boolean | null {
  if (value === null || value === undefined) return null;
  const rule = THRESHOLDS[key] as { min?: number; max?: number };
  return (rule.min === undefined || value >= rule.min) && (rule.max === undefined || value <= rule.max);
}
