const number = new Intl.NumberFormat("en");

export const count = (value: number) => number.format(value);

/** "1 document", "2 documents" */
export const plural = (value: number, noun: string) =>
  `${count(value)} ${noun}${value === 1 ? "" : "s"}`;

export function duration(milliseconds: number | null | undefined): string {
  if (milliseconds == null) return "–";
  if (milliseconds < 1) return "< 1 ms";
  if (milliseconds < 1000) return `${Math.round(milliseconds)} ms`;
  if (milliseconds < 60_000) return `${(milliseconds / 1000).toFixed(1)} s`;
  const seconds = Math.round(milliseconds / 1000);
  return `${Math.floor(seconds / 60)} min ${seconds % 60} s`;
}

export function fileSize(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 ** 2) return `${Math.round(bytes / 1024)} KB`;
  return `${(bytes / 1024 ** 2).toFixed(1)} MB`;
}

export const score = (value: number | null | undefined, digits = 3) =>
  value == null ? "–" : value.toFixed(digits);

export const dateTime = (iso: string) =>
  new Date(iso).toLocaleString("en", { dateStyle: "medium", timeStyle: "short" });

export function timeAgo(iso: string, now = Date.now()): string {
  const seconds = Math.max(0, (now - Date.parse(iso)) / 1000);
  if (seconds < 60) return "just now";
  if (seconds < 3600) return `${Math.floor(seconds / 60)} min ago`;
  if (seconds < 86_400) return `${Math.floor(seconds / 3600)} h ago`;
  const days = Math.floor(seconds / 86_400);
  return days < 30 ? `${plural(days, "day")} ago` : dateTime(iso);
}

export function pages(start: number | null, end: number | null): string {
  if (start === null) return "";
  return end === null || end === start ? `page ${start}` : `pages ${start}–${end}`;
}

export const MODE_NAMES = { vector: "Vector", bm25: "BM25", hybrid: "Hybrid" } as const;

export const STRATEGY_NAMES = {
  fixed: "Fixed size",
  sliding: "Sliding window",
  recursive: "Recursive",
  semantic: "Semantic",
} as const;
