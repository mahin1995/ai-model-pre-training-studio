import { describe, expect, it } from "vitest";
import { artifactId } from "./artifactId";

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
});
