import { afterEach, describe, expect, it, vi } from "vitest";
import { confirmBaseModelLicense, deleteBaseModel, listBaseModels, verifyBaseModel } from "./baseModels";

afterEach(() => vi.unstubAllGlobals());

describe("base-model API", () => {
  it("lists, verifies and confirms licenses with an explicit acknowledgement", async () => {
    const fetcher = vi.fn().mockImplementation(async () => Response.json({})); vi.stubGlobal("fetch", fetcher);
    await listBaseModels(); await verifyBaseModel("m 1"); await confirmBaseModelLicense("m 1", "personal-study");
    expect(fetcher.mock.calls.map((call) => call[0])).toEqual(["/api/base-models", "/api/base-models/m%201/verify", "/api/base-models/m%201/license"]);
    expect(JSON.parse(fetcher.mock.calls[2][1].body)).toEqual({ acknowledged: true, usage: "personal-study", note: null });
  });
  it("treats an empty 204 delete response as success", async () => {
    const fetcher = vi.fn().mockImplementation(async () => new Response(null, { status: 204 })); vi.stubGlobal("fetch", fetcher);
    await expect(deleteBaseModel("m")).resolves.toBeUndefined();
    expect(fetcher.mock.calls[0][1].method).toBe("DELETE");
  });
  it("surfaces tampering errors from the server", async () => {
    vi.stubGlobal("fetch", vi.fn().mockImplementation(async () => Response.json({ detail: "Base model files changed after import. Delete and re-import it." }, { status: 409 })));
    await expect(verifyBaseModel("m")).rejects.toThrow("re-import");
  });
});
