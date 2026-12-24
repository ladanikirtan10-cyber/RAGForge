import type { ChunkingStrategy } from "../api/types";
import { count, STRATEGY_NAMES } from "../lib/format";
import type { MethodResult } from "./page";

/** One row per method, with its cuts drawn to scale. */
export function MethodTable({
  results,
  shown,
  onShow,
}: {
  results: MethodResult[];
  shown: ChunkingStrategy;
  onShow: (strategy: ChunkingStrategy) => void;
}) {
  return (
    <div className="mb-8 overflow-x-auto">
      <table className="w-full min-w-[38rem] text-left text-sm">
        <caption className="sr-only">Chunks by method</caption>
        <thead className="text-muted">
          <tr className="border-b border-line">
            {["Method", "Chunks", "Shortest", "Average", "Longest", "Cuts"].map((name) => (
              <th key={name} className="py-2 pr-4 font-medium">
                {name}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {results.map(({ strategy, preview }) => (
            <tr key={strategy} className="border-b border-line/50 tabular-nums">
              <th className="py-2 pr-4 font-normal">
                {results.length > 1 ? (
                  <button
                    type="button"
                    aria-pressed={strategy === shown}
                    onClick={() => onShow(strategy)}
                    className="underline decoration-line underline-offset-4 hover:decoration-ink aria-pressed:font-semibold aria-pressed:decoration-ink"
                  >
                    {STRATEGY_NAMES[strategy]}
                  </button>
                ) : (
                  STRATEGY_NAMES[strategy]
                )}
              </th>
              <td className="pr-4">{count(preview.chunk_count)}</td>
              <td className="pr-4">{count(preview.min_characters)}</td>
              <td className="pr-4">{count(Math.round(preview.average_characters))}</td>
              <td className="pr-4">{count(preview.max_characters)}</td>
              <td className="w-2/5">
                <Cuts preview={preview} />
              </td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

function Cuts({ preview }: { preview: MethodResult["preview"] }) {
  const length = Array.from(preview.text).length;
  return (
    <svg viewBox={`0 0 ${length} 10`} preserveAspectRatio="none" className="h-4 w-full" aria-hidden>
      <rect width={length} height="10" className="fill-raised" />
      {preview.chunks.slice(1).map((chunk) => (
        <line
          key={chunk.index}
          x1={chunk.char_start}
          x2={chunk.char_start}
          y1="0"
          y2="10"
          className="stroke-ink"
          strokeWidth="1.5"
          vectorEffect="non-scaling-stroke"
        />
      ))}
    </svg>
  );
}
