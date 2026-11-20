import { describe, expect, it } from "vitest";
import { filterPage } from "./filterPage";

const rows = Array.from({ length: 12 }, (_, i) => ({ label: `Run ${i + 1}`, state: i % 2 ? "completed" : "queued" }));
const search = (row: typeof rows[number]) => `${row.label} ${row.state}`;

describe("artifact list paging", () => {
  it("shows five in stable order and clamps stale pages after deletion", () => {
    expect(filterPage(rows, "", 1, search).items.map((row) => row.label)).toEqual(["Run 1", "Run 2", "Run 3", "Run 4", "Run 5"]);
    expect(filterPage(rows, "", 3, search).items).toHaveLength(2);
    const shortened = filterPage(rows.slice(0, 3), "", 3, search);
    expect(shortened.page).toBe(1);
    expect(shortened.items).toHaveLength(3);
  });
  it("filters case-insensitively by all terms and handles no matches", () => {
    expect(filterPage(rows, " RUN  completed ", 1, search).total).toBe(6);
    expect(filterPage(rows, "not found", 9, search)).toMatchObject({ total: 0, pages: 1, page: 1, items: [] });
  });
});
