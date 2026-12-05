import { describe, expect, it } from "vitest";
import { adapterKey, describeChange, verdict } from "./evaluation";
import type { Comparison, ComparisonRow } from "../types/evaluation";

const row = (measure: string, change: number | null, better: boolean | null): ComparisonRow =>
  ({ measure, label: measure, candidate: 0.8, baseline: 0.6, change, better });
const comparison = (primary: ComparisonRow, baseline: string | null = "Qwen/Qwen3-1.7B"): Comparison =>
  ({ runId: "r", candidate: "c", baseline, items: 10, rows: [primary], improved: 5, worse: 2, primary, reviewed: { candidate: 0, baseline: 0 } });

describe("evaluation helpers", () => {
  it("builds the same candidate key as the backend", () => {
    expect(adapterKey("Qwen/Qwen3-1.7B", "1a2b3c4d-5e6f", 24)).toBe("Qwen/Qwen3-1.7B+lora-1a2b3c4d-s24");
  });

  it("describes changes in percentage points or raw values", () => {
    expect(describeChange(0.2, true)).toBe("+20.0 pts (better)");
    expect(describeChange(0.05, false, false)).toBe("+0.050 (worse)");
    expect(describeChange(null, null)).toBe("—");
  });

  it("states whether fine-tuning beat the base and on what basis", () => {
    expect(verdict(comparison(row("reviewedCorrectRate", 0.1, true)))).toContain("beat the zero-shot base on reviewed answers: +10.0 pts");
    expect(verdict(comparison(row("allFactsRate", -0.1, false)))).toContain("did not beat the zero-shot base on the automatic fact screen");
    expect(verdict(comparison(row("allFactsRate", 0.1, true), null))).toContain("not in this run");
  });
});
