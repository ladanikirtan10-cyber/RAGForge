import type { Citation, Passage } from "../api/types";
import { pages, score } from "../lib/format";

const GONE = "This text is gone: its document was deleted or indexed again.";

export function SourceLine({
  source,
}: {
  source: Pick<Citation, "source_name" | "page_start" | "page_end">;
}) {
  const page = pages(source.page_start, source.page_end);
  return (
    <span className="wrap-anywhere">
      {source.source_name}
      {page && <span className="text-muted">, {page}</span>}
    </span>
  );
}

export function EvidenceText({ text }: { text: string | null }) {
  return text === null ? (
    <p className="text-sm text-muted">{GONE}</p>
  ) : (
    <p className="evidence max-w-[75ch]">{text}</p>
  );
}

/** Every number that led to a passage's position. */
export function PassageScores({ passage }: { passage: Passage }) {
  const rows = [
    ["Cosine similarity", score(passage.vector_score), passage.vector_rank],
    ["BM25", score(passage.bm25_score, 2), passage.bm25_rank],
    ["Rank fusion", score(passage.rrf_score, 4), passage.original_rank],
    ["Cross-encoder", score(passage.rerank_score, 2), passage.final_rank],
  ].filter(([, value]) => value !== "–");
  return (
    <dl className="flex flex-wrap gap-x-8 gap-y-2 text-sm">
      {rows.map(([name, value, rank]) => (
        <div key={name}>
          <dt className="text-muted">{name}</dt>
          <dd className="tabular-nums">
            {value} <span className="text-muted">(rank {rank})</span>
          </dd>
        </div>
      ))}
    </dl>
  );
}
