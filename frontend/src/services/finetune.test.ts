import { describe, expect, it } from "vitest";
import { DEFAULT_CONFIG, configProblems, describeRunProgress, formatDuration, totalSteps } from "./finetune";

describe("fine-tuning helpers", () => {
  it("accepts the recommended configuration", () => {
    expect(configProblems(DEFAULT_CONFIG, 40960)).toEqual([]);
  });

  it("flags batches, alpha, learning rate and sequence length", () => {
    const problems = configProblems({ ...DEFAULT_CONFIG, microBatch: 3, loraAlpha: 4, learningRate: 0.01, maxSequence: 4096 }, 2048);
    expect(problems).toHaveLength(4);
    expect(problems[0]).toContain("multiple of the micro-batch");
  });

  it("counts optimizer steps like the training process", () => {
    expect(totalSteps(113, { effectiveBatch: 16, epochs: 3 })).toBe(24);
    expect(totalSteps(6, { effectiveBatch: 4, epochs: 3 })).toBe(6);
  });

  it("describes progress", () => {
    expect(describeRunProgress({ stage: "training", step: 5, totalSteps: 24, trainLoss: 1.23456, etaSeconds: 600 }))
      .toBe("Training · step 5 of 24 · train loss 1.235 · about 10 min left");
    expect(formatDuration(3720)).toBe("1 h 2 min");
    expect(describeRunProgress(null)).toBe("");
  });
});
