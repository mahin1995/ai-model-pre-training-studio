export type Threshold = [">=" | "<=", number];

export interface FinalTest {
  id: string; sftVersionId: string; runId: string; frozenBy: string; createdAt: string;
  protocol: {
    candidates: { key: string }[]; baseModelId: string; checkpointIds: string[]; thresholds: Record<string, Threshold>;
    maxNewTokens: number; decoding: string; promptSet: { file: string; sha256: string; items: number }; datasetVersion: number; note: string | null;
  };
}

export interface ComparisonRow { measure: string; label: string; candidate: number | null; baseline: number | null; change: number | null; better: boolean | null }
export interface Comparison {
  runId: string; candidate: string; baseline: string | null; items: number; rows: ComparisonRow[]; improved: number; worse: number;
  primary: ComparisonRow; reviewed: { candidate: number; baseline: number }; finalTest?: { datasetVersion: number } | null;
}

export interface Release {
  id: string; name: string; status: "building" | "ready" | "failed"; checkpointId: string | null;
  request: { checkpointId: string; candidate: string; evaluationRuns: string[]; limitations: string };
  manifest: { files: Record<string, { sizeBytes: number; sha256: string }>; zip?: { sizeBytes: number; sha256: string };
    comparisons: { runId: string; finalTest: boolean; baseline: string | null; primary: ComparisonRow; improved: number; worse: number }[] } | null;
  verification: { passed: boolean; samples?: number; matched?: number; mismatches?: { id: string; recorded: string; regenerated: string }[]; error?: string; checkedAt: string } | null;
  error: string | null; createdBy: string; createdAt: string;
}
