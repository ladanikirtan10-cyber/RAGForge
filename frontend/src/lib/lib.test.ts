import { describe, expect, it } from "vitest";

import type { Passage } from "../api/types";
import { duration, fileSize, pages, plural, timeAgo } from "./format";
import { layoutLanes } from "./lanes";
import { segmentText, splitCitations } from "./text";

describe("segmentText", () => {
  const span = (char_start: number, char_end: number) => ({ char_start, char_end });

  it("cuts at every boundary and names the owners", () => {
    expect(segmentText("abcdefgh", [span(0, 4), span(3, 6)])).toEqual([
      { text: "abc", owners: [0] },
      { text: "d", owners: [0, 1] },
      { text: "ef", owners: [1] },
      { text: "gh", owners: [] },
    ]);
  });

  it("counts characters like the API, not UTF-16 units", () => {
    const segments = segmentText("🤖🤖 arm", [span(0, 2), span(3, 6)]);
    expect(segments.map((segment) => segment.text)).toEqual(["🤖🤖", " ", "arm"]);
  });

  it("keeps the whole text", () => {
    const spans = Array.from({ length: 30 }, (_, i) => span(i * 7, i * 7 + 12));
    const text = "x".repeat(300);
    expect(
      segmentText(text, spans)
        .map((segment) => segment.text)
        .join(""),
    ).toBe(text);
  });
});

describe("splitCitations", () => {
  it("only turns known labels into citations", () => {
    expect(splitCitations("Oil it [1], not [7]. a[0]", [1])).toEqual([
      { text: "Oil it " },
      { label: 1 },
      { text: ", not " },
      { text: "[7]" },
      { text: ". a" },
      { text: "[0]" },
    ]);
  });
});

describe("layoutLanes", () => {
  const passage = (fields: Partial<Passage>) =>
    ({ vector_rank: null, bm25_rank: null, original_rank: 1, final_rank: 1, ...fields }) as Passage;
  const passages = [
    passage({ vector_rank: 3, bm25_rank: 1, original_rank: 2, final_rank: 1 }),
    passage({ vector_rank: 1, original_rank: 1, final_rank: 2 }),
  ];

  it("joins both searches at the fused rank, then the final one", () => {
    const lanes = layoutLanes(passages, "hybrid", true);
    const paths = lanes.edges.map((e) => `${e.passage}:${e.method} ${e.from.rank}>${e.to.rank}`);
    expect(paths.sort()).toEqual([
      "0:bm25 1>2",
      "0:rerank 2>1",
      "0:vector 3>2",
      "1:rerank 1>2",
      "1:vector 1>1",
    ]);
  });

  it("ends in the order of the list", () => {
    const last = layoutLanes(passages, "hybrid", true).nodes.filter((n) => n.method === "rerank");
    expect(last.map((node) => node.passage)).toEqual([0, 1]);
    expect(last[0]!.y).toBeLessThan(last[1]!.y);
  });

  it("leaves out steps that did not happen", () => {
    const methods = layoutLanes(passages, "vector", true).columns.map((c) => c.method);
    expect(methods).toEqual(["vector", "rerank"]);
    expect(layoutLanes(passages, "hybrid", false).columns).toHaveLength(3);
  });
});

describe("format", () => {
  it.each([
    [null, "–"],
    [0.4, "< 1 ms"],
    [65, "65 ms"],
    [4700, "4.7 s"],
    [119_700, "2 min 0 s"],
  ])("duration %s", (value, text) => expect(duration(value)).toBe(text));

  it("chooses readable units", () => {
    expect(fileSize(900)).toBe("900 B");
    expect(fileSize(3 * 1024 ** 2)).toBe("3.0 MB");
    expect(plural(1, "chunk")).toBe("1 chunk");
    expect(plural(1200, "chunk")).toBe("1,200 chunks");
    expect(pages(2, 2)).toBe("page 2");
    expect(pages(2, 3)).toBe("pages 2–3");
    expect(pages(null, null)).toBe("");
  });

  it("says how long ago something was", () => {
    const now = Date.parse("2026-01-02T12:00:00Z");
    expect(timeAgo("2026-01-02T12:00:05Z", now)).toBe("just now");
    expect(timeAgo("2026-01-02T09:30:00Z", now)).toBe("2 h ago");
    expect(timeAgo("2026-01-01T09:30:00Z", now)).toBe("1 day ago");
  });
});
