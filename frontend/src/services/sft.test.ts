import { afterEach, describe, expect, it, vi } from "vitest";
import { changedFields, editExample, importDraftFile, parseClauses, previewTokens, reviewExample, saveSplitPlan } from "./sft";
import type { SftEditable } from "../types/sft";

afterEach(() => vi.unstubAllGlobals());

const base: SftEditable = { kind: "answered", question: "q", excerpt: "e", answer: "a (Clause: 7.8)", clauses: ["7.8"], sourceLabel: "OM-A 7.8" };

describe("Q&A dataset API", () => {
  it("sends edits with the revision, reviews with the reviewer, and plan confirmations", async () => {
    const fetcher = vi.fn().mockImplementation(async () => Response.json({})); vi.stubGlobal("fetch", fetcher);
    await editExample("x 1", 3, { question: "new" });
    await reviewExample("x 1", 4, "approve", "Mahin");
    await saveSplitPlan({ "OM-A 7.5": "validation" }, true, "Mahin");
    await importDraftFile("batch 1.jsonl");
    await previewTokens("m", 2048, "x");
    expect(fetcher.mock.calls.map((c) => [c[0], c[1].method])).toEqual([
      ["/api/sft/examples/x%201", "PATCH"], ["/api/sft/examples/x%201/review", "POST"], ["/api/sft/split-plan", "PUT"],
      ["/api/sft/draft-files/batch%201.jsonl/import", "POST"], ["/api/sft/preview", "POST"]]);
    expect(JSON.parse(fetcher.mock.calls[0][1].body)).toEqual({ revision: 3, question: "new" });
    expect(JSON.parse(fetcher.mock.calls[1][1].body)).toEqual({ revision: 4, decision: "approve", reviewer: "Mahin", notes: null });
    expect(JSON.parse(fetcher.mock.calls[4][1].body)).toEqual({ baseModelId: "m", maxLength: 2048, exampleId: "x", allApproved: false });
  });
  it("surfaces contract errors from the server", async () => {
    vi.stubGlobal("fetch", vi.fn().mockImplementation(async () => Response.json({ detail: "The answer must end with (Clause: <number>)." }, { status: 422 })));
    await expect(editExample("x", 0, { answer: "no" })).rejects.toThrow("Clause");
  });
});

describe("editing helpers", () => {
  it("sends only changed fields", () => {
    expect(changedFields(base, base)).toEqual({});
    expect(changedFields(base, { ...base, answer: "b (Clause: 7.9)", clauses: ["7.9"] })).toEqual({ answer: "b (Clause: 7.9)", clauses: ["7.9"] });
  });
  it("parses comma-separated clauses", () => {
    expect(parseClauses(" 7.8, 7.5.2(5) ,, ")).toEqual(["7.8", "7.5.2(5)"]);
  });
});
