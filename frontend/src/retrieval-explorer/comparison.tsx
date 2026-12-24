import { useState } from "react";

import type { Mode, Passage, Retrieval } from "../api/types";
import { SourceLine } from "../components/passages";
import { MethodName } from "../components/ui";
import { duration, score } from "../lib/format";

/** What the score that orders each method's results is, and how to write it. */
const SCORES: Record<Mode, (passage: Passage) => string> = {
  vector: (passage) => `similarity ${score(passage.vector_score)}`,
  bm25: (passage) => `BM25 ${score(passage.bm25_score, 2)}`,
  hybrid: (passage) => `fusion ${score(passage.rrf_score, 4)}`,
};

/** The results of all three methods side by side. Pointing at a passage finds it in the others. */
export function Comparison({ results }: { results: Retrieval[] }) {
  const [active, setActive] = useState<string | null>(null);
  return (
    <div className="grid gap-8 md:grid-cols-3 md:gap-6">
      {results.map((result) => {
        const passages = result.passages.filter((passage) => passage.selected);
        return (
          <section key={result.mode} aria-label={result.mode}>
            <h3 className="mb-2 flex justify-between border-b border-line pb-2 text-sm">
              <span className="font-semibold">
                <MethodName method={result.mode} />
              </span>
              <span className="text-muted">
                {duration(Object.values(result.timings_ms).reduce((sum, ms) => sum + ms, 0))}
              </span>
            </h3>
            {passages.length === 0 && <p className="py-3 text-sm text-muted">Nothing found</p>}
            <ol>
              {passages.map((passage) => (
                  <li
                    key={passage.final_rank}
                    onPointerEnter={() => setActive(passage.chunk_id)}
                    onPointerLeave={() => setActive(null)}
                    className={`rounded-md p-3 text-sm ${
                      active !== null && active === passage.chunk_id ? "bg-raised" : ""
                    }`}
                  >
                    <p className="mb-1 flex justify-between gap-2 text-xs text-muted">
                      <span>
                        {passage.final_rank}. <SourceLine source={passage} />
                      </span>
                      <span className="tabular-nums">{SCORES[result.mode](passage)}</span>
                    </p>
                    <p className="line-clamp-4 font-serif leading-relaxed">
                      {passage.text ?? "Text no longer available"}
                    </p>
                  </li>
              ))}
            </ol>
          </section>
        );
      })}
    </div>
  );
}
