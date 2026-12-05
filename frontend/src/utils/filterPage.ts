export const ARTIFACT_PAGE_SIZE = 5;

export function filterPage<T>(items: readonly T[], query: string, page: number, searchText: (item: T) => string) {
  const terms = query.trim().toLocaleLowerCase().split(/\s+/).filter(Boolean);
  const matches = terms.length ? items.filter((item) => {
    const text = searchText(item).toLocaleLowerCase();
    return terms.every((term) => text.includes(term));
  }) : items;
  const total = matches.length;
  const pages = Math.max(1, Math.ceil(total / ARTIFACT_PAGE_SIZE));
  const current = Math.max(1, Math.min(Math.floor(page) || 1, pages));
  return { items: matches.slice((current - 1) * ARTIFACT_PAGE_SIZE, current * ARTIFACT_PAGE_SIZE), total, pages, page: current };
}
