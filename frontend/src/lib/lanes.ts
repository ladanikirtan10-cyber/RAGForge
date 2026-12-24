/** Geometry of the rank lanes: how passages move from the first search to the final order. */
import type { Mode, Passage } from "../api/types";

export type Method = Mode | "rerank";

export interface Node {
  passage: number;
  method: Method;
  rank: number;
  x: number;
  y: number;
}

export interface Edge {
  passage: number;
  method: Method;
  from: Node;
  to: Node;
}

export interface Lanes {
  nodes: Node[];
  edges: Edge[];
  width: number;
  height: number;
  columns: { method: Method; x: number; y: number }[];
}

export const ROW = 48;
export const HEADER = 28;
const COLUMN = 150;
const MARGIN = 28;

/**
 * Lay out the lanes. In hybrid mode the first column holds both searches, vector above BM25, and
 * they merge in the second. Each column sorts the passages by rank; the last one matches the rows
 * of the list beside it. Nodes keep their true rank, which may skip numbers.
 */
export function layoutLanes(passages: Passage[], mode: Mode, reranked: boolean): Lanes {
  const height = HEADER + passages.length * ROW;
  const lanes: Lanes = { nodes: [], edges: [], width: 0, height, columns: [] };
  let x = MARGIN;

  const column = (method: Method, rankOf: (p: Passage) => number | null, top = 0, share = 1) => {
    const available = (height - HEADER) * share;
    const slot = Math.min(ROW, available / Math.max(1, passages.length));
    const nodes = passages
      .map((passage, index) => ({ index, rank: rankOf(passage) }))
      .filter((item): item is { index: number; rank: number } => item.rank !== null)
      .sort((a, b) => a.rank - b.rank)
      .map(({ index, rank }, position) => ({
        passage: index,
        method,
        rank,
        x,
        y: HEADER + top * (height - HEADER) + (position + 0.5) * slot,
      }));
    lanes.columns.push({ method, x, y: top * (height - HEADER) + HEADER / 2 });
    lanes.nodes.push(...nodes);
    return nodes;
  };
  const connect = (from: Node[], to: Node[], method: Method) => {
    for (const start of from) {
      const end = to.find((node) => node.passage === start.passage);
      if (end) lanes.edges.push({ passage: start.passage, method, from: start, to: end });
    }
  };

  let last: Node[];
  if (mode === "hybrid") {
    // The lower half starts a little lower, so that its heading has room.
    const vector = column("vector", (p) => p.vector_rank, 0, 0.46);
    const bm25 = column("bm25", (p) => p.bm25_rank, 0.54, 0.46);
    x += COLUMN;
    last = column("hybrid", (p) => p.original_rank);
    connect(vector, last, "vector");
    connect(bm25, last, "bm25");
  } else {
    last = column(mode, (p) => p.original_rank);
  }
  if (reranked) {
    x += COLUMN;
    const final = column("rerank", (p) => p.final_rank);
    connect(last, final, "rerank");
  }
  lanes.width = x + MARGIN;
  return lanes;
}
