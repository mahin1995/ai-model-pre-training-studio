import { useState, type ReactNode } from "react";
import { filterPage } from "../utils/filterPage";

type ArtifactListProps<T> = {
  items: T[];
  label: string;
  searchText: (item: T) => string;
  className?: string;
  children: (item: T) => ReactNode;
};

/** Filtering and paging affect the list only; the owning screen keeps its selection. */
export function ArtifactList<T>({ items, label, searchText, className, children }: ArtifactListProps<T>) {
  const [query, setQuery] = useState("");
  const [page, setPage] = useState(1);
  const result = filterPage(items, query, page, searchText);
  return <section className="artifact-list" aria-label={`${label} list`}>
    <div className="artifact-list-toolbar"><label className="artifact-list-search"><span>Filter {label.toLowerCase()}</span><input type="search" aria-label={`Filter ${label.toLowerCase()}`} value={query} placeholder="Search name, ID or status" onChange={(event) => { setQuery(event.target.value); setPage(1); }}/></label><span className="artifact-list-count" aria-live="polite">{result.total} {result.total === 1 ? "result" : "results"}</span></div>
    {result.total ? <div className={className}>{result.items.map(children)}</div> : <p className="artifact-list-empty" role="status">{items.length ? "No results match this filter." : `No ${label.toLowerCase()} yet.`}</p>}
    {result.total > 0 && <div className="artifact-list-pagination"><button type="button" className="secondary" disabled={result.page <= 1} onClick={() => setPage(result.page - 1)}>Previous</button><span aria-live="polite">Page {result.page} of {result.pages}</span><button type="button" className="secondary" disabled={result.page >= result.pages} onClick={() => setPage(result.page + 1)}>Next</button></div>}
  </section>;
}
