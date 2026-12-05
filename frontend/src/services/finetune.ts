import { request } from "./api";
import type { FinetuneMetrics, FinetuneProgress, FinetuneRun, LoraConfig } from "../types/finetune";

const run = (id: string) => `/finetune/runs/${encodeURIComponent(id)}`;

export const DEFAULT_CONFIG: LoraConfig = {
  loraRank: 16, loraAlpha: 32, loraDropout: 0.05, learningRate: 2e-4, warmupRatio: 0.04, weightDecay: 0,
  microBatch: 2, effectiveBatch: 16, maxSequence: 1536, epochs: 3, evalEvery: 4, samplePrompts: 2,
  sampleMaxTokens: 192, gradientCheckpointing: true, seed: 1234, device: "auto",
};
/** bf16 LoRA on a 12 GB GPU; larger bases need QLoRA, which is not installed. */
export const MAX_BASE_BYTES = 5.5 * 1024 ** 3;

export const listRuns = (signal?: AbortSignal) => request<FinetuneRun[]>("/finetune/runs", { signal });
export const createRun = (body: { name: string; baseModelId: string; sftVersionId: string; config: LoraConfig; initFrom: { runId: string; step: number } | null }) =>
  request<FinetuneRun>("/finetune/runs", { method: "POST", body: JSON.stringify(body) });
export const getMetrics = (id: string, signal?: AbortSignal) => request<FinetuneMetrics>(`${run(id)}/metrics`, { signal });
export const cancelRun = (id: string) => request<FinetuneRun>(`${run(id)}/cancel`, { method: "POST" });
export const resumeRun = (id: string) => request<FinetuneRun>(`${run(id)}/resume`, { method: "POST" });
export const deleteRun = (id: string) => request<void>(run(id), { method: "DELETE" });

export const isRunActive = (r: FinetuneRun) => r.status === "queued" || r.status === "running";

/** Client-side checks that mirror the API, so mistakes show before submitting. */
export function configProblems(config: LoraConfig, maxPositions?: number | null): string[] {
  const problems: string[] = [];
  if (config.effectiveBatch % config.microBatch !== 0) problems.push("The effective batch must be a multiple of the micro-batch.");
  if (config.loraAlpha < config.loraRank / 2 || config.loraAlpha > config.loraRank * 4) problems.push("Keep LoRA alpha between half and four times the rank.");
  if (config.learningRate < 1e-5 || config.learningRate > 5e-4) problems.push("Use a learning rate between 0.00001 and 0.0005.");
  if (maxPositions && config.maxSequence > maxPositions) problems.push(`This base supports at most ${maxPositions} tokens per example.`);
  return problems;
}

/** Optimizer steps for a dataset size, matching the training process. */
export const totalSteps = (trainExamples: number, config: Pick<LoraConfig, "effectiveBatch" | "epochs">) =>
  Math.ceil(trainExamples / config.effectiveBatch) * config.epochs;

export function formatDuration(seconds: number): string {
  if (seconds < 60) return `${Math.round(seconds)} s`;
  if (seconds < 3600) return `${Math.round(seconds / 60)} min`;
  return `${Math.floor(seconds / 3600)} h ${Math.round((seconds % 3600) / 60)} min`;
}

export function describeRunProgress(p: FinetuneProgress | null): string {
  if (!p) return "";
  const labels: Record<string, string> = { starting: "Starting", verifying: "Checking base model and dataset hashes", training: "Training", stopping: "Saving a checkpoint, then stopping", "reload-check": "Reloading the best checkpoint to check its logits", queued: "Queued" };
  const parts = [labels[p.stage] ?? p.stage];
  if (p.step !== undefined && p.totalSteps) parts.push(`step ${p.step} of ${p.totalSteps}`);
  if (p.trainLoss !== undefined) parts.push(`train loss ${p.trainLoss.toFixed(3)}`);
  if (p.validationLoss !== undefined) parts.push(`validation loss ${p.validationLoss.toFixed(3)}`);
  if (p.etaSeconds !== undefined && p.stage === "training") parts.push(`about ${formatDuration(p.etaSeconds)} left`);
  return parts.join(" · ");
}
