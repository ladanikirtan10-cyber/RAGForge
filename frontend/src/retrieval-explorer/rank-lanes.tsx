import type { Mode, Passage } from "../api/types";
import { METHOD_NAMES } from "../components/ui";
import { layoutLanes } from "../lib/lanes";

/** Traces each passage from the first search through fusion to the final order. */
export function RankLanes({
  passages,
  mode,
  reranked,
  active,
  onActivate,
}: {
  passages: Passage[];
  mode: Mode;
  reranked: boolean;
  active: number | null;
  onActivate: (passage: number | null) => void;
}) {
  const lanes = layoutLanes(passages, mode, reranked);
  const fade = (passage: number) => (active === null || active === passage ? 1 : 0.15);
  return (
    <svg
      width={lanes.width}
      height={lanes.height}
      role="img"
      aria-label="How each passage moved between rankings. The same ranks are listed with each passage."
      className="shrink-0"
      onPointerLeave={() => onActivate(null)}
    >
      {lanes.columns.map(({ method, x, y }) => (
        <text
          key={method}
          x={x}
          y={y}
          textAnchor="middle"
          dominantBaseline="middle"
          className="fill-muted text-xs"
        >
          {method === "hybrid" ? "Fused" : METHOD_NAMES[method]}
        </text>
      ))}
      {lanes.edges.map(({ passage, method, from, to }) => {
        const middle = (from.x + to.x) / 2;
        return (
          <path
            key={`${passage}-${method}`}
            d={`M${from.x} ${from.y}C${middle} ${from.y} ${middle} ${to.y} ${to.x} ${to.y}`}
            fill="none"
            strokeWidth={active === passage ? 3 : 2}
            stroke={`var(--color-${method})`}
            opacity={fade(passage)}
            className="transition-opacity"
          />
        );
      })}
      {lanes.nodes.map(({ passage, method, rank, x, y }) => (
        <g
          key={`${passage}-${method}`}
          opacity={fade(passage)}
          className="transition-opacity"
          onPointerEnter={() => onActivate(passage)}
        >
          <circle cx={x} cy={y} r="14" fill="transparent" />
          <circle
            cx={x}
            cy={y}
            r="10"
            fill="var(--color-ground)"
            stroke={`var(--color-${method})`}
            strokeWidth="2"
          />
          <text
            x={x}
            y={y + 0.5}
            textAnchor="middle"
            dominantBaseline="middle"
            className="fill-ink text-[11px] tabular-nums"
          >
            {rank}
          </text>
        </g>
      ))}
    </svg>
  );
}
