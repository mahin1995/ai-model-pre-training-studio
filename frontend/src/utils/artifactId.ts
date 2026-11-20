/** Compact, reversible 128-bit UUID reference. The original UUID remains the identity. */
export function artifactId(kind: string, id: string): string {
  const hex = id.replaceAll("-", "").toLowerCase();
  if (!/^[0-9a-f]{32}$/.test(hex)) return `${kind}-${id}`;
  const bytes = hex.match(/../g)!.map((pair) => String.fromCharCode(parseInt(pair, 16))).join("");
  const compact = btoa(bytes).replaceAll("+", "-").replaceAll("/", "_").replaceAll("=", "");
  return `${kind}-${compact}`;
}
