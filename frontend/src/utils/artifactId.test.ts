import { describe, expect, it } from "vitest";
import { artifactId, shortArtifactId } from "./artifactId";

describe("artifactId", () => {
  it("produces stable compact references without losing UUID bits", () => {
    const first = "12345678-0000-4000-8000-000000000001";
    const second = "12345678-0000-4000-8000-000000000002";
    const label = artifactId("SEQ", first);
    expect(label).toMatch(/^SEQ-[A-Za-z0-9_-]{22}$/);
    expect(label).toBe(artifactId("SEQ", first.toUpperCase()));
    expect(label).not.toBe(artifactId("SEQ", second));
    const bytes = atob(label.slice(4).replaceAll("-", "+").replaceAll("_", "/") + "==");
    expect([...bytes].map((char) => char.charCodeAt(0).toString(16).padStart(2, "0")).join(""))
      .toBe(first.replaceAll("-", ""));
  });

  it("preserves non-UUID identities without inventing an identifier", () => {
    expect(artifactId("RUN", "unknown-id")).toBe("RUN-unknown-id");
  });

  it("shortens labels and extends them only when selector IDs collide", () => {
    const a = "12345678-0000-4000-8000-000000000001";
    const b = "12345678-0000-4000-8000-000000000002";
    const c = "abcdef12-0000-4000-8000-000000000003";
    expect(shortArtifactId("SEQ", c, [a, c])).toHaveLength(10);
    const first = shortArtifactId("SEQ", a, [a, b, c]);
    const second = shortArtifactId("SEQ", b, [a, b, c]);
    expect(first).not.toBe(second);
    expect(first.length).toBeGreaterThan(10);
    expect(artifactId("SEQ", a).startsWith(first)).toBe(true);
    expect(artifactId("SEQ", b).startsWith(second)).toBe(true);
    expect(shortArtifactId("SEQ", a, [a, c])).not.toBe(first);
    expect(shortArtifactId("SEQ", "legacy-id", ["legacy-id"])).toBe("SEQ-legacy-id");
  });
});
