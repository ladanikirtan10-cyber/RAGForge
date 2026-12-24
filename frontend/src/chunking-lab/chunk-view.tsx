import { useState } from "react";

import type { ChunkingPreview } from "../api/types";
import { Button } from "../components/ui";
import { count, pages, plural } from "../lib/format";
import { segmentText } from "../lib/text";

const STEP = 60;

/** The text with its chunks as alternating bands. Shared text is underlined. */
export function ChunkView({ preview }: { preview: ChunkingPreview }) {
  const [limit, setLimit] = useState(STEP);
  const [active, setActive] = useState(0);
  const chunks = preview.chunks.slice(0, limit);
  const last = chunks.at(-1);
  // Only cut as much text as is shown.
  const text = Array.from(preview.text)
    .slice(0, limit >= preview.chunk_count ? undefined : last?.char_end)
    .join("");
  const selected = preview.chunks[active];
  const tooLong = preview.chunks.filter((chunk) => chunk.token_count > preview.max_tokens).length;
  return (
    <div className="space-y-5">
      {preview.is_excerpt && (
        <p className="text-sm text-muted">
          Only the first {count(Array.from(preview.text).length)} characters of this document are
          shown.
        </p>
      )}
      {tooLong > 0 && (
        <p className="max-w-[70ch] text-sm text-caution">
          {plural(tooLong, "chunk")} exceed the {preview.max_tokens} tokens the embedding model
          reads. Vector search would ignore the rest of their text.
        </p>
      )}
      {selected && (
        <dl className="flex flex-wrap gap-x-8 gap-y-2 rounded-lg bg-panel px-4 py-3 text-sm">
          {(
            [
              ["Chunk", `${selected.index + 1} of ${preview.chunk_count}`],
              ["Characters", `${count(selected.char_start)}–${count(selected.char_end)}`],
              ["Length", count(selected.char_end - selected.char_start)],
              ["Tokens", count(selected.token_count)],
              ["Page", pages(selected.page_start, selected.page_end).replace(/^pages? /, "")],
            ] as const
          ).map(
            ([label, value]) =>
              value && (
                <div key={label}>
                  <dt className="text-muted">{label}</dt>
                  <dd className="tabular-nums">{value}</dd>
                </div>
              ),
          )}
        </dl>
      )}
      <p className="evidence max-w-[75ch]">
        {segmentText(text, chunks).map((segment, index) => {
          const owner = segment.owners.at(-1);
          if (owner === undefined) return segment.text;
          return (
            <span
              key={index}
              onClick={() => setActive(owner)}
              title={
                segment.owners.length > 1
                  ? `Shared by chunks ${segment.owners.map((i) => i + 1).join(" and ")}`
                  : `Chunk ${owner + 1}`
              }
              className={`cursor-pointer rounded-sm box-decoration-clone py-0.5 ${
                segment.owners.includes(active)
                  ? "bg-ink text-ground"
                  : owner % 2
                    ? "bg-line"
                    : "bg-raised"
              } ${segment.owners.length > 1 ? "underline decoration-dotted underline-offset-4" : ""}`}
            >
              {segment.text}
            </span>
          );
        })}
      </p>
      <div className="flex flex-wrap items-center gap-2">
        <Button disabled={active === 0} onClick={() => setActive(active - 1)}>
          Previous chunk
        </Button>
        <Button
          disabled={active + 1 >= preview.chunk_count}
          onClick={() => {
            setActive(active + 1);
            if (active + 1 >= limit) setLimit(limit + STEP);
          }}
        >
          Next chunk
        </Button>
        {limit < preview.chunk_count && (
          <Button variant="quiet" onClick={() => setLimit(limit + STEP)}>
            Show more text
          </Button>
        )}
      </div>
    </div>
  );
}
