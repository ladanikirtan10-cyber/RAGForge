import { ChevronDown } from "lucide-react";
import { useState } from "react";

import type { Passage, Retrieval } from "../api/types";
import { EvidenceText, PassageScores, SourceLine } from "../components/passages";
import { Button, Empty } from "../components/ui";
import { duration, plural } from "../lib/format";
import { HEADER, ROW } from "../lib/lanes";
import { RankLanes } from "./rank-lanes";

const SHOWN = 8;

export function RetrievalResult({ retrieval }: { retrieval: Retrieval }) {
  const [active, setActive] = useState<number | null>(null);
  const [all, setAll] = useState(false);
  const { passages, mode, reranked, timings_ms: timings } = retrieval;
  if (passages.length === 0) {
    return (
      <Empty title="Nothing was found">
        {mode === "bm25"
          ? "No document contains any of these words. Vector search also finds other wordings."
          : "The knowledge base has no indexed documents, or none match."}
      </Empty>
    );
  }
  const shown = all ? passages : passages.slice(0, SHOWN);
  const used = passages.filter((passage) => passage.selected).length;
  const showLanes = mode === "hybrid" || reranked;
  return (
    <div>
      <p className="mb-4 max-w-[75ch] text-sm text-muted">
        {plural(passages.length, "candidate")} in {duration(timings.retrieval)}
        {reranked && `, reranked in ${duration(timings.reranking)}`}. The first {used} are the
        result.
        {retrieval.search_query !== retrieval.question &&
          ` Searched for: “${retrieval.search_query}”`}
      </p>
      {reranked && (
        <p className="mb-4 max-w-[75ch] text-sm text-muted">
          The reranking scores come from a pretrained cross-encoder. RAGForge did not train it. What
          RAGForge does itself is choose the candidates, order them by score and keep both ranks.
        </p>
      )}
      <div className="flex gap-4">
        {showLanes && (
          <div className="hidden md:block">
            <RankLanes
              passages={shown}
              mode={mode}
              reranked={reranked}
              active={active}
              onActivate={setActive}
            />
          </div>
        )}
        {/* Rows are as high as the lanes' rows, so each line ends at its passage. */}
        <ol className="min-w-0 flex-1" style={{ paddingTop: showLanes ? HEADER : 0 }}>
          {shown.map((passage, index) => (
            <li
              key={passage.final_rank}
              style={{ height: ROW }}
              className={`flex items-center gap-3 border-b text-sm ${
                index + 1 === used ? "border-muted" : "border-line/50"
              } ${passage.selected ? "" : "opacity-60"}`}
              onPointerEnter={() => setActive(index)}
              onPointerLeave={() => setActive(null)}
            >
              <span className="w-6 shrink-0 text-right font-semibold tabular-nums">
                {passage.final_rank}
              </span>
              <a href={`#passage-${passage.final_rank}`} className="min-w-0 flex-1 hover:underline">
                <span className="block truncate font-serif">
                  {passage.text ?? "Text no longer available"}
                </span>
                <span className="block truncate text-xs text-muted">
                  <SourceLine source={passage} />
                </span>
              </a>
              {reranked && <Move passage={passage} />}
            </li>
          ))}
        </ol>
      </div>
      {passages.length > SHOWN && (
        <Button variant="quiet" className="mt-2" onClick={() => setAll(!all)}>
          {all ? "Show fewer" : `Show all ${passages.length} candidates`}
        </Button>
      )}
      <h3 className="mt-10 mb-3 text-lg font-semibold">Passages in full</h3>
      <ol className="divide-y divide-line border-y border-line">
        {shown.map((passage) => (
          <PassageDetails key={passage.final_rank} passage={passage} />
        ))}
      </ol>
    </div>
  );
}

/** How reranking changed the position. */
function Move({ passage }: { passage: Passage }) {
  const change = passage.original_rank - passage.final_rank;
  const text = change === 0 ? "same" : change > 0 ? `up ${change}` : `down ${-change}`;
  return <span className="w-16 shrink-0 text-right text-xs text-muted">{text}</span>;
}

function PassageDetails({ passage }: { passage: Passage }) {
  const terms = Object.entries(passage.term_scores).sort((a, b) => b[1] - a[1]);
  return (
    <li id={`passage-${passage.final_rank}`} className="scroll-mt-4 py-5 target:bg-panel">
      <div className="flex gap-4">
        <span className="w-6 shrink-0 text-right font-semibold tabular-nums">
          {passage.final_rank}
        </span>
        <div className="min-w-0 flex-1 space-y-3">
          <p className="text-sm">
            <SourceLine source={passage} />
          </p>
          <EvidenceText text={passage.text} />
          <PassageScores passage={passage} />
          <details className="group text-sm">
            <summary className="flex items-center gap-1 text-muted">
              <ChevronDown className="size-4 -rotate-90 group-open:rotate-0" aria-hidden />
              Why it ranks here
            </summary>
            <div className="mt-2 space-y-2 pl-5">
              <p className="wrap-anywhere">{passage.explanation}</p>
              {terms.length > 0 && (
                <p className="wrap-anywhere text-muted">
                  Matching words by BM25 score:{" "}
                  {terms.map(([term, value]) => `${term} ${value.toFixed(2)}`).join(", ")}
                </p>
              )}
            </div>
          </details>
        </div>
      </div>
    </li>
  );
}
