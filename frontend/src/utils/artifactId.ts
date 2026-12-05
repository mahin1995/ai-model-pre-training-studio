/** Compact, reversible 128-bit UUID reference. The original UUID remains the identity. */
export function artifactId(kind: string, id: string): string {
  const hex = id.replaceAll("-", "").toLowerCase();
  if (!/^[0-9a-f]{32}$/.test(hex)) return `${kind}-${id}`;
  const bytes = hex.match(/../g)!.map((pair) => String.fromCharCode(parseInt(pair, 16))).join("");
  const compact = btoa(bytes).replaceAll("+", "-").replaceAll("/", "_").replaceAll("=", "");
  return `${kind}-${compact}`;
}

/** Short label unique among the current selector's IDs; full IDs remain the values. */
export function shortArtifactId(kind: string, id: string, peers: readonly string[]): string {
  const full = artifactId(kind, id);
  const prefix = `${kind}-`;
  const value = full.slice(prefix.length);
  if (!/^[0-9a-f]{32}$/i.test(id.replaceAll("-", ""))) return full;
  const others = peers.filter((peer) => peer !== id).map((peer) => artifactId(kind, peer).slice(prefix.length));
  let length = 6;
  while (length < value.length && others.some((other) => other.startsWith(value.slice(0, length)))) length++;
  return prefix + value.slice(0, length);
}
