/** Text positions from the API count characters. JavaScript counts UTF-16 units, so an emoji is 2. */
export interface Span {
  char_start: number;
  char_end: number;
}

export interface Segment {
  text: string;
  /** Indexes of the spans that contain this piece. Two or more means an overlap. */
  owners: number[];
}

/** Cut a text wherever a span starts or ends. Spans must be in order. */
export function segmentText(text: string, spans: Span[]): Segment[] {
  const characters = Array.from(text);
  const cuts = new Set([0, characters.length]);
  for (const span of spans) cuts.add(span.char_start).add(span.char_end);
  const borders = [...cuts].sort((a, b) => a - b);
  const segments: Segment[] = [];
  let first = 0;
  for (let i = 0; i + 1 < borders.length; i++) {
    const start = borders[i]!;
    const end = borders[i + 1]!;
    while (first < spans.length && spans[first]!.char_end <= start) first++;
    const owners: number[] = [];
    for (let s = first; s < spans.length && spans[s]!.char_start <= start; s++) {
      if (spans[s]!.char_end >= end) owners.push(s);
    }
    segments.push({ text: characters.slice(start, end).join(""), owners });
  }
  return segments;
}

export type AnswerPart = { text: string } | { label: number };

/** Split an answer at its citations. Labels without a citation stay text. */
export function splitCitations(answer: string, known: number[]): AnswerPart[] {
  return answer
    .split(/(\[\d+\])/)
    .filter(Boolean)
    .map((part) => {
      const label = Number(/^\[(\d+)\]$/.exec(part)?.[1]);
      return known.includes(label) ? { label } : { text: part };
    });
}
