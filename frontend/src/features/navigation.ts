/** Sidebar structure: shared workspace pages, then everything pre-training needs, then everything fine-tuning needs. */
export type GroupId = "workspace" | "pretraining" | "finetuning";
export type FinetunePhase = "B" | "C" | "D" | "E" | "F";

export interface NavItem {
  page: string;
  label: string;
  route: string;
  phase?: FinetunePhase;
}

export interface NavGroup {
  id: GroupId;
  title: string;
  items: NavItem[];
}

const slug = (text: string) => text.toLowerCase().replaceAll("&", "-and-").replace(/[^a-z0-9]+/g, "-").replace(/^-|-$/g, "");
const item = (page: string, label = page, prefix = ""): NavItem => ({ page, label, route: `#/${prefix}${slug(page)}` });
const phase = (page: string, id: FinetunePhase): NavItem => ({ ...item(page, page, "fine-tuning/"), phase: id });

export const NAV_GROUPS: NavGroup[] = [
  { id: "workspace", title: "Common", items: [item("Overview"), item("Project Setup"), item("Environment")] },
  {
    id: "pretraining", title: "Pre-training", items: [
      item("Datasets"), item("Tokenizer"), item("Model Config"), item("Pre-training", "Train model"), item("Test model"),
    ],
  },
  {
    id: "finetuning", title: "Fine-tuning", items: [
      phase("Base models", "B"), phase("Zero-shot test", "C"), phase("Q&A dataset", "D"), phase("LoRA training", "E"), phase("Evaluate & release", "F"),
    ],
  },
];

export const NAV_ITEMS = NAV_GROUPS.flatMap((g) => g.items);
export const FINETUNE_PAGES = NAV_GROUPS[2].items;
export const LAST_FINETUNE_KEY = "studio.finetune.page";

export const findItem = (page: string) => NAV_ITEMS.find((i) => i.page === page);
export const groupOf = (page: string) => NAV_GROUPS.find((g) => g.items.some((i) => i.page === page))?.id ?? "workspace";
export const routeFor = (page: string) => findItem(page)?.route ?? "#/overview";
export const isFinetunePage = (page: string) => FINETUNE_PAGES.some((i) => i.page === page);

/** Old links from before the grouped sidebar keep working. */
const ALIASES: Record<string, string> = { "#/evaluation": "Test model", "#/playground": "Test model" };

export function pageFromHash(hash: string, lastFinetune?: string | null): string {
  const found = NAV_ITEMS.find((i) => i.route === hash);
  if (found) return found.page;
  if (ALIASES[hash]) return ALIASES[hash];
  if (hash === "#/fine-tuning" || hash.startsWith("#/fine-tuning/"))
    return lastFinetune && isFinetunePage(lastFinetune) ? lastFinetune : FINETUNE_PAGES[0].page;
  return "Overview";
}
