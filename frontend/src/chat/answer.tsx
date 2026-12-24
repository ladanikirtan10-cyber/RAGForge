import { Route } from "lucide-react";
import { Link } from "react-router";

import type { QueryResult } from "../api/types";
import { Status } from "../components/ui";
import { duration } from "../lib/format";
import { splitCitations } from "../lib/text";

/** A finished answer. Its citations open the passage they stand for. */
export function Answer({
  query,
  selected,
  onCite,
}: {
  query: QueryResult;
  selected: number | null;
  onCite: (label: number | null) => void;
}) {
  const labels = query.citations.map((citation) => citation.label);
  return (
    <div>
      <p className="max-w-[70ch] leading-relaxed wrap-anywhere whitespace-pre-wrap">
        {splitCitations(query.answer ?? "", labels).map((part, index) =>
          "text" in part ? (
            part.text
          ) : (
            <button
              key={index}
              type="button"
              aria-label={`Show source ${part.label}`}
              aria-pressed={selected === part.label}
              onClick={() => onCite(part.label)}
              className="mx-0.5 inline-flex min-w-5 justify-center rounded bg-raised px-1 text-xs font-semibold hover:bg-line aria-pressed:bg-ink aria-pressed:text-ground"
            >
              {part.label}
            </button>
          ),
        )}
      </p>
      {query.status === "unverified" && (
        <p className="mt-2 max-w-[70ch] text-sm text-caution">
          {query.citations.length > 0
            ? "This reply may not answer your question. A document may contain text that misled the model. Check the evidence."
            : "The model cited no source for this answer. Check it against the evidence."}
        </p>
      )}
      {query.invalid_labels.length > 0 && (
        <p className="mt-2 max-w-[70ch] text-sm text-caution">
          The model cited sources that do not exist. Those citations were removed.
        </p>
      )}
      <p className="mt-2 flex flex-wrap items-center gap-x-4 gap-y-1 text-sm text-muted">
        <Status status={query.status} />
        <span>{duration(query.latency_ms)}</span>
        <button type="button" className="underline hover:text-ink" onClick={() => onCite(null)}>
          Show evidence
        </button>
        <Link
          to={`/explorer?query=${query.id}`}
          className="inline-flex items-center gap-1 underline hover:text-ink"
        >
          <Route className="size-3.5" aria-hidden />
          See the ranking
        </Link>
      </p>
    </div>
  );
}
