export type SftSplit = "train" | "validation" | "test" | "excluded";
export type SftStatus = "draft" | "approved" | "rejected";
export type SftKind = "answered" | "insufficient";

export interface SftFamily {
  family: string;
  document: string;
  file: string;
  split: SftSplit;
  proposed: SftSplit;
  examples: { draft: number; approved: number; rejected: number; insufficient: number };
}

export interface SftPlan {
  confirmed: { by: string; at: string } | null;
  families: SftFamily[];
  documents: { id: string; file: string; label: string; sha256: string; hasText: boolean }[];
}

export interface SftReview { decision: "approved" | "rejected" | "reopened"; by: string | null; at: string; notes: string | null; edited?: boolean }

export interface SftExample {
  id: string;
  kind: SftKind;
  question: string;
  excerpt: string;
  answer: string;
  clauses: string[];
  sourceLabel: string;
  document: string;
  family: string;
  split: SftSplit | null;
  status: SftStatus;
  reviews: SftReview[];
  draft: { kind: SftKind; question: string; excerpt: string; answer: string; clauses: string[]; sourceLabel: string };
  draftedBy: string;
  batch: string | null;
  revision: number;
  edited: boolean;
  checks: { errors: string[]; warnings: string[] };
  createdAt: string;
  updatedAt: string;
}

export type SftEditable = Pick<SftExample, "kind" | "question" | "excerpt" | "answer" | "clauses" | "sourceLabel">;

export interface SftSplitSummary { approved: number; approvedInsufficient: number; draft: number; rejected: number; insufficientShare: number | null }
export interface SftSummary {
  splits: Record<SftSplit, SftSplitSummary>;
  target: { train: [number, number]; insufficientShare: [number, number] };
  planConfirmed: boolean;
}

export interface SftDraftFile { file: string; drafts: number; imported: number; sha256: string }
export interface SftImportResult { file: string; created: number; duplicates: number; problems: { line: number; error: string }[] }

export interface SftVersion {
  id: string;
  version: number;
  createdAt: string;
  manifest: {
    publishedBy: string;
    note: string | null;
    templateVersion: string;
    warnings: string[];
    splits: Record<"train" | "validation" | "test", { examples: number; insufficient: number; insufficientShare: number | null; families: string[]; sha256: string }>;
  };
}

export interface SftPreviewToken { id: number; piece: string; text: string; supervised: boolean }
export interface SftPreview {
  templateVersion: string;
  maxLength: number;
  eosToken: string | null;
  preview?: { promptTokens: number; supervisedTokens: number; totalTokens: number; tokens: SftPreviewToken[] } | { error: string };
  lengths?: { count: number; max: number | null; p95: number | null; mean: number | null; rejected: { exampleId: string; error: string }[] };
}
