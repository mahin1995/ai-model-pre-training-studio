export type ReviewCorrect = "yes" | "partial" | "no";
export type ReviewClause = "yes" | "no" | "not-applicable";

export interface BakeoffMetrics {
  items: number;
  answered: number;
  insufficient: number;
  factRecall: number | null;
  allFactsRate: number | null;
  citationRate: number | null;
  falseAbstainRate: number | null;
  abstainRate: number | null;
  exactAbstainRate: number | null;
  banglaMajorityRate: number | null;
  meanBanglaRatio: number | null;
  repetitionRate: number | null;
  hitLimitRate: number | null;
  emptyRate: number | null;
  meanSecondsPerItem: number | null;
}

export interface ReviewSummary {
  reviewed: number;
  correct: number;
  partial: number;
  wrong: number;
  correctRate: number | null;
  unsupportedCitations: number;
  meanBanglaQuality: number | null;
}

export interface BakeoffModel {
  repoId: string;
  revision: string;
  id?: string;
  error?: string | null;
  metrics?: BakeoffMetrics;
  runtime?: { deviceName: string; parameters: number; tokensPerSecond: number | null; tokensPerBanglaChar: number | null; peakCudaBytes: number | null; generalBanglaBitsPerChar?: number | null };
  baseRepoId?: string;
  adapter?: { runId: string; runName: string; step: number; checkpointId: string; validationLoss: number | null };
  review?: ReviewSummary | null;
}

export interface BakeoffRunSummary {
  id: string;
  promptSet: { name: string; version: number; items: number; sha256: string };
  maxNewTokens: number;
  models: BakeoffModel[];
}

export interface BakeoffItem {
  id: string;
  kind: "answered" | "insufficient";
  clause: string;
  sourceLabel: string;
  family: string;
  question: string;
  expected: string;
  excerpt: string;
}

export interface ItemScores {
  factRecall?: number;
  allFacts?: boolean;
  cited?: boolean;
  falseAbstain?: boolean;
  correctAbstain?: boolean;
  exactAbstain: boolean;
  abstained: boolean;
  banglaRatio: number;
  repetition: number;
  hitLimit: boolean;
  empty: boolean;
}

export interface BakeoffOutput {
  id: string;
  output: string;
  outputTokens: number;
  hitLimit: boolean;
  seconds: number;
  scores: ItemScores | null;
}

export interface Review {
  correct: ReviewCorrect | null;
  clauseSupported: ReviewClause | null;
  banglaQuality: number | null;
  notes: string | null;
  updatedAt?: string;
}

export interface BakeoffRun {
  id: string;
  promptSet: BakeoffRunSummary["promptSet"] & { provenance?: { reviewStatus?: string; draftedBy?: string }; insufficientReply?: string };
  maxNewTokens: number;
  models: BakeoffModel[];
  items: BakeoffItem[];
  outputs: Record<string, Record<string, BakeoffOutput>>;
  reviews: Record<string, Record<string, Review>>;
  reviewSummary: Record<string, ReviewSummary>;
}
