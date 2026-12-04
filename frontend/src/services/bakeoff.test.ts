import { afterEach, describe, expect, it, vi } from "vitest";
import { getBakeoff, listBakeoffs, meetsThreshold, saveReview } from "./bakeoff";

afterEach(() => vi.unstubAllGlobals());

describe("bake-off API", () => {
  it("reads runs and saves one review per model and item", async () => {
    const fetcher = vi.fn().mockImplementation(async () => Response.json({})); vi.stubGlobal("fetch", fetcher);
    await listBakeoffs(); await getBakeoff("20261204T150000Z");
    await saveReview("20261204T150000Z", "Qwen/Qwen3-1.7B", "dev-001", { correct: "partial", clauseSupported: "yes", banglaQuality: 4, notes: "" });
    expect(fetcher.mock.calls.map((call) => call[0])).toEqual(["/api/bakeoffs", "/api/bakeoffs/20261204T150000Z", "/api/bakeoffs/20261204T150000Z/reviews"]);
    expect(fetcher.mock.calls[2][1].method).toBe("PUT");
    expect(JSON.parse(fetcher.mock.calls[2][1].body)).toEqual({ repoId: "Qwen/Qwen3-1.7B", itemId: "dev-001", correct: "partial", clauseSupported: "yes", banglaQuality: 4, notes: null });
  });
  it("applies minimum and maximum thresholds and leaves missing values undecided", () => {
    expect(meetsThreshold("allFactsRate", 0.85)).toBe(true);
    expect(meetsThreshold("allFactsRate", 0.849)).toBe(false);
    expect(meetsThreshold("falseAbstainRate", 0.05)).toBe(true);
    expect(meetsThreshold("falseAbstainRate", 0.06)).toBe(false);
    expect(meetsThreshold("unsupportedCitations", 0)).toBe(true);
    expect(meetsThreshold("unsupportedCitations", 1)).toBe(false);
    expect(meetsThreshold("correctRate", null)).toBeNull();
  });
});
