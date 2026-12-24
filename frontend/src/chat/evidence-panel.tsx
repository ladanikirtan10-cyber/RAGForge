import { X } from "lucide-react";
import { useEffect, useRef } from "react";

import { useRetrieval } from "../api/hooks";
import type { Passage, QueryResult } from "../api/types";
import { EvidenceText, SourceLine } from "../components/passages";
import { Loaded } from "../components/ui";
import { count } from "../lib/format";

const REASONS: Record<string, string> = {
  irrelevant: "not relevant enough",
  duplicate: "repeats another passage",
  over_budget: "no room left",
};

function explain(query: QueryResult, given: number): string {
  if (given === 0) return "Nothing found was relevant enough, so the model was not asked.";
  if (query.timings_ms.generation === undefined) {
    return "The question names a code that appears in none of these passages, so the model was not asked.";
  }
  return `The model saw these passages and nothing else (${count(query.context_tokens ?? 0)} tokens).`;
}

/** The passages the model was given, and those that were held back. */
export function EvidencePanel({
  query,
  selected,
  onClose,
}: {
  query: QueryResult;
  selected: number | null;
  onClose: () => void;
}) {
  const retrieval = useRetrieval(query.id);
  return (
    <aside
      aria-label="Evidence"
      className="fixed inset-0 z-10 overflow-y-auto bg-panel p-5 xl:sticky xl:top-9 xl:z-0 xl:max-h-[calc(100dvh-4.5rem)] xl:self-start xl:rounded-lg"
    >
      <div className="mb-1 flex items-center justify-between">
        <h2 className="text-lg font-semibold">Evidence</h2>
        <button
          type="button"
          aria-label="Close evidence"
          onClick={onClose}
          className="rounded-md p-2 hover:bg-raised"
        >
          <X className="size-4" />
        </button>
      </div>
      <Loaded query={retrieval}>
        {({ passages }) => {
          const given = passages
            .filter((passage) => passage.in_context)
            .sort((a, b) => a.context_label! - b.context_label!);
          const heldBack = passages.filter((passage) => passage.excluded_reason);
          return (
            <>
              <p className="mb-4 text-sm text-muted">
                {explain(query, given.length)}
              </p>
              <ol className="space-y-4">
                {given.map((passage) => (
                  <GivenPassage
                    key={passage.context_label}
                    passage={passage}
                    cited={query.citations.some((c) => c.label === passage.context_label)}
                    selected={passage.context_label === selected}
                  />
                ))}
              </ol>
              {heldBack.length > 0 && (
                <details className="mt-6 text-sm" open={given.length === 0}>
                  <summary className="text-muted">Held back ({heldBack.length})</summary>
                  <ul className="mt-3 space-y-3">
                    {heldBack.map((passage) => (
                      <li key={passage.final_rank}>
                        <p className="text-xs text-muted">
                          <SourceLine source={passage} />:{" "}
                          {REASONS[passage.excluded_reason!] ?? passage.excluded_reason}
                        </p>
                        <p className="line-clamp-2 font-serif">{passage.text}</p>
                      </li>
                    ))}
                  </ul>
                </details>
              )}
            </>
          );
        }}
      </Loaded>
    </aside>
  );
}

function GivenPassage({
  passage,
  cited,
  selected,
}: {
  passage: Passage;
  cited: boolean;
  selected: boolean;
}) {
  const ref = useRef<HTMLLIElement>(null);
  useEffect(() => {
    if (selected) ref.current?.scrollIntoView({ block: "nearest" });
  }, [selected]);
  return (
    <li
      ref={ref}
      aria-current={selected}
      className="border-l-2 border-line pl-4 aria-[current=true]:border-ink"
    >
      <p className="mb-1 flex gap-2 text-sm">
        <span className="font-semibold">{passage.context_label}</span>
        <span className="min-w-0 flex-1">
          <SourceLine source={passage} />
        </span>
        <span className="text-muted">{cited ? "cited" : "not cited"}</span>
      </p>
      <EvidenceText text={passage.text} />
    </li>
  );
}
