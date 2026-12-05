import { afterEach, describe, expect, it, vi } from "vitest";
import { deletePromptSet, describeProgress, formatParameters, lookupModel, progressFraction, retryJob, searchModels, startBakeoff, startImport, SUGGESTIONS, uploadPromptSet } from "./baseModelJobs";
import type { BaseModelJob } from "../types/baseModelJobs";

afterEach(() => vi.unstubAllGlobals());

const job = (overrides: Partial<BaseModelJob>): BaseModelJob => ({
  id: "j", kind: "import", status: "running", request: { repoId: "Qwen/Qwen3-0.6B", revision: "a".repeat(40) }, progress: {},
  result: null, error: null, cancelRequested: false, createdAt: "", startedAt: null, finishedAt: null, ...overrides,
} as BaseModelJob);

describe("base-model jobs API", () => {
  it("sends lookups, imports, bake-offs and retries to the job endpoints", async () => {
    const fetcher = vi.fn().mockImplementation(async () => Response.json({})); vi.stubGlobal("fetch", fetcher);
    await lookupModel(" Qwen/Qwen3-0.6B "); await startImport("Qwen/Qwen3-0.6B", "a".repeat(40));
    await startBakeoff("dev.json", ["m1"], 384); await retryJob("j 1");
    expect(fetcher.mock.calls.map((call) => call[0])).toEqual(["/api/base-model-lookup?repoId=Qwen%2FQwen3-0.6B",
      "/api/base-model-jobs/imports", "/api/base-model-jobs/bakeoffs", "/api/base-model-jobs/j%201/retry"]);
    expect(JSON.parse(fetcher.mock.calls[2][1].body)).toEqual({ promptSet: "dev.json", modelIds: ["m1"], adapterIds: [], maxNewTokens: 384, runId: null });
  });
  it("surfaces conflicts such as a duplicate import", async () => {
    vi.stubGlobal("fetch", vi.fn().mockImplementation(async () => Response.json({ detail: "This model is already being imported." }, { status: 409 })));
    await expect(startImport("o/m", "a".repeat(40))).rejects.toThrow("already being imported");
  });
});

describe("progress", () => {
  it("describes downloads with size, speed and time left", () => {
    const running = job({ progress: { stage: "downloading", file: "model.safetensors", doneBytes: 512 * 1024 ** 2, totalBytes: 1024 ** 3, bytesPerSecond: 1024 ** 2 } });
    expect(progressFraction(running.progress)).toBe(0.5);
    expect(describeProgress(running)).toBe("Downloading · model.safetensors · 512 MiB of 1.00 GiB · 1.0 MiB/s · about 9 min left");
  });
  it("counts bake-off answers across models", () => {
    const running = job({ kind: "bakeoff", progress: { stage: "generating", model: "Qwen/Qwen3-1.7B", modelIndex: 2, models: 2, itemsDone: 29, itemsTotal: 58 } });
    expect(progressFraction(running.progress)).toBe(0.75);
    expect(describeProgress(running)).toBe("Generating answers · Qwen/Qwen3-1.7B (2 of 2) · 29 of 58 answers");
  });
  it("explains queued GPU work and cancellation", () => {
    expect(describeProgress(job({ kind: "bakeoff", status: "queued" }))).toContain("other GPU jobs");
    expect(describeProgress(job({ progress: { stage: "load-check" }, cancelRequested: true }))).toBe("Loading offline on the GPU to check it works · cancelling…");
    expect(progressFraction({ stage: "load-check" })).toBeNull();
  });
});

describe("Hugging Face browsing", () => {
  afterEach(() => vi.unstubAllGlobals());

  it("searches with size, sort and the Bengali tag", async () => {
    const fetcher = vi.fn().mockImplementation(async () => Response.json([])); vi.stubGlobal("fetch", fetcher);
    await searchModels({ q: "gemma", maxParameters: "2B", sort: "likes", bangla: true });
    const url = new URL(fetcher.mock.calls[0][0], "http://x");
    expect(url.pathname).toBe("/api/base-model-search");
    expect(Object.fromEntries(url.searchParams)).toEqual({ q: "gemma", sort: "likes", bangla: "true", limit: "30", maxParameters: "2B" });
    await searchModels({ q: "", maxParameters: "", sort: "downloads", bangla: false });
    expect(new URL(fetcher.mock.calls[1][0], "http://x").searchParams.has("maxParameters")).toBe(false);
  });

  it("formats parameter counts and marks gated suggestions", () => {
    expect(formatParameters(1_543_714_304)).toBe("1.54B");
    expect(formatParameters(494_032_768)).toBe("494M");
    expect(formatParameters(null)).toBe("—");
    expect(SUGGESTIONS.filter((s) => s.gated).map((s) => s.repoId.split("/")[0])).toEqual(["google", "meta-llama", "google"]);
  });
  it("uploads prompt-set files as they are and deletes by file name", async () => {
    const fetcher = vi.fn().mockImplementation(async () => Response.json({})); vi.stubGlobal("fetch", fetcher);
    await uploadPromptSet('{"name":"x"}');
    await deletePromptSet("my set-v1.json");
    expect(fetcher.mock.calls[0][0]).toBe("/api/prompt-sets");
    expect(fetcher.mock.calls[0][1]).toMatchObject({ method: "POST", body: '{"name":"x"}' });
    expect(fetcher.mock.calls[1][0]).toBe("/api/prompt-sets/my%20set-v1.json");
  });
});
