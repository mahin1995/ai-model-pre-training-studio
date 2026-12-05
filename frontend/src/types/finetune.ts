export interface LoraConfig {
  loraRank: 4 | 8 | 16 | 32 | 64;
  loraAlpha: number;
  loraDropout: number;
  learningRate: number;
  warmupRatio: number;
  weightDecay: number;
  microBatch: number;
  effectiveBatch: number;
  maxSequence: number;
  epochs: number;
  evalEvery: number;
  samplePrompts: number;
  sampleMaxTokens: number;
  gradientCheckpointing: boolean;
  seed: number;
  device: "auto" | "cuda" | "cpu";
}

export type FinetuneStatus = "queued" | "running" | "completed" | "failed" | "cancelled";

export interface FinetuneCheckpoint {
  id: string; step: number; epoch: number; trainLoss: number | null; validationLoss: number | null;
  best: boolean; sizeBytes: number; createdAt: string;
}

export interface FinetuneProgress {
  stage: string; step?: number; totalSteps?: number; epoch?: number; trainLoss?: number; validationLoss?: number;
  learningRate?: number; secondsPerStep?: number; etaSeconds?: number; device?: string; peakCudaBytes?: number | null;
  trainExamples?: number; validationExamples?: number;
}

export interface ReloadCheck { passed: boolean; maxAbsDifference: number; argmaxMatches: boolean; tolerance?: number; device?: string }

export interface FinetuneRun {
  id: string; name: string; status: FinetuneStatus; baseModelId: string; sftVersionId: string;
  config: LoraConfig; configSha256: string;
  lineage: {
    baseModel: { id: string; repoId: string; revision: string; filesSha256: string };
    dataset: { id: string; version: number; splits: Record<string, { sha256: string; examples: number }> };
    templateVersion: string; initAdapter: { runId: string; step: number; adapterSha256: string } | null;
  };
  progress: FinetuneProgress | null;
  result: { bestCheckpoint: FinetuneCheckpoint; finalCheckpoint: FinetuneCheckpoint; reloadCheck: ReloadCheck; trainMinutes: number } | null;
  error: string | null; attempts: number; cancelRequested: boolean; checkpoints: FinetuneCheckpoint[];
  createdAt: string; startedAt: string | null; finishedAt: string | null;
}

export interface FinetuneSample { id: string | null; question: string | null; expected: string; output: string }
export interface FinetuneMetrics {
  train: { step: number; epoch: number; loss: number; learningRate: number }[];
  evaluations: { step: number; epoch: number; validationLoss: number; samples: FinetuneSample[] }[];
  start: { totalSteps: number; trainExamples: number; validationExamples: number; trainableParameters: number; parameters: number; deviceName: string } | null;
}
