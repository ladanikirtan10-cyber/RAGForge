import type { ChunkingStrategy } from "../api/types";
import { STRATEGY_NAMES } from "../lib/format";
import { NumberField, SelectField } from "./ui";

export interface ChunkingValues {
  strategy: ChunkingStrategy;
  size: number;
  overlap: number;
}

export const STRATEGIES = Object.keys(STRATEGY_NAMES) as ChunkingStrategy[];

export const STRATEGY_HINTS: Record<ChunkingStrategy, string> = {
  fixed: "Cuts every so many characters, wherever that falls.",
  sliding: "Cuts at a fixed size, and repeats the end of each chunk in the next.",
  recursive: "Cuts between paragraphs, else sentences, else words. Can repeat text.",
  semantic: "Cuts where the topic changes, measured with embeddings.",
};

export const allowsOverlap = (strategy: ChunkingStrategy) =>
  strategy === "sliding" || strategy === "recursive";

/** The overlap to use after a change of method. Without one, a sliding window would not slide. */
export function overlapFor(strategy: ChunkingStrategy, { size, overlap }: ChunkingValues): number {
  if (!allowsOverlap(strategy)) return 0;
  return strategy === "sliding" ? overlap || Math.round(size / 5) : overlap;
}

export function ChunkingFields({
  value,
  onChange,
}: {
  value: ChunkingValues;
  onChange: (value: ChunkingValues) => void;
}) {
  const setStrategy = (strategy: ChunkingStrategy) =>
    onChange({ ...value, strategy, overlap: overlapFor(strategy, value) });
  return (
    <>
      <SelectField
        label="Chunking method"
        hint={STRATEGY_HINTS[value.strategy]}
        value={value.strategy}
        onChange={(strategy) => setStrategy(strategy as ChunkingStrategy)}
        options={STRATEGIES.map((key) => ({ value: key, label: STRATEGY_NAMES[key] }))}
      />
      <div className="grid grid-cols-2 gap-4">
        <NumberField
          label="Chunk size"
          hint="Characters, at most"
          min={20}
          max={20000}
          value={value.size}
          onChange={(size) => onChange({ ...value, size })}
        />
        {allowsOverlap(value.strategy) && (
          <NumberField
            label="Overlap"
            hint="Characters repeated"
            min={0}
            max={value.size ? Math.floor(value.size / 2) : undefined}
            value={value.overlap}
            onChange={(overlap) => onChange({ ...value, overlap })}
          />
        )}
      </div>
    </>
  );
}
