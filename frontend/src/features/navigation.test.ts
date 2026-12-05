import { describe, expect, it } from "vitest";
import { NAV_ITEMS, groupOf, pageFromHash, routeFor } from "./navigation";

describe("navigation", () => {
  it("gives every page a unique route that maps back to it", () => {
    const routes = NAV_ITEMS.map((i) => i.route);
    expect(new Set(routes).size).toBe(routes.length);
    for (const i of NAV_ITEMS) expect(pageFromHash(routeFor(i.page))).toBe(i.page);
    expect(routeFor("Evaluate & release")).toBe("#/fine-tuning/evaluate-and-release");
    expect(routeFor("Q&A dataset")).toBe("#/fine-tuning/q-and-a-dataset");
  });

  it("groups pages by workflow", () => {
    expect(groupOf("Environment")).toBe("workspace");
    expect(groupOf("Tokenizer")).toBe("pretraining");
    expect(groupOf("LoRA training")).toBe("finetuning");
  });

  it("keeps old links working", () => {
    expect(pageFromHash("#/evaluation")).toBe("Test model");
    expect(pageFromHash("#/playground")).toBe("Test model");
    expect(pageFromHash("#/fine-tuning")).toBe("Base models");
    expect(pageFromHash("#/fine-tuning", "LoRA training")).toBe("LoRA training");
    expect(pageFromHash("#/fine-tuning", "Bogus")).toBe("Base models");
    expect(pageFromHash("#/nowhere")).toBe("Overview");
  });
});
