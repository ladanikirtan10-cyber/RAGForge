"""Checks the model's citations against the passages it was given."""

import re
from dataclasses import dataclass

from rag_engine.generation.context import BuiltContext

_NUMBERS = r"\d{1,3}(?:(?:\s*[,;&]\s*|\s+and\s+)\d{1,3})*"
# The prompt asks for "[1]". Small models also write "[1, 2]", "[Passage 1]", "[id="1"]",
# or repeat the opening tag of the passage.
_CITATION = re.compile(
    r"(?P<space>[ ]?)(?:"
    rf"[\[\u3010]\s*(?:(?:passages?|sources?|ids?)\s*[=:#]?\s*)?[\"']?(?P<list>{_NUMBERS})[\"']?"
    r"\s*[\]\u3011]"
    r"|</?passage\s+id=[\"']?(?P<tag>\d{1,3})[\"']?[^<>]*>)",
    re.IGNORECASE,
)


# "[The arm needs oil.] [1]": the model put its answer in brackets too.
_WRAPPED = re.compile(r"^\[(?!\d+\])([^\[\]]+)\](?=\s*(?:\[|$))")


@dataclass(frozen=True, slots=True)
class Citation:
    """A citation, resolved to the passage it stands for."""

    label: int
    chunk_id: str
    document_id: str
    source_name: str
    page_start: int | None
    page_end: int | None


@dataclass(frozen=True, slots=True)
class CitationCheck:
    """An answer whose every remaining citation points at a passage the model was given."""

    text: str
    citations: list[Citation]
    invalid_labels: list[int]


def check_citations(answer: str, context: BuiltContext) -> CitationCheck:
    """Resolve citations, write them uniformly as ``[1][2]``, and remove invented ones.

    This proves that a cited passage exists and was used as input. It does not prove that the
    passage supports the sentence.
    """
    by_label = {passage.label: passage for passage in context.passages}
    cited: dict[int, Citation] = {}
    invalid: list[int] = []

    def resolve(match: re.Match[str]) -> str:
        kept = ""
        for number in re.findall(r"\d+", match["list"] or match["tag"]):
            label = int(number)
            if label not in by_label:
                invalid.append(label)
                continue
            chunk = by_label[label].chunk
            cited.setdefault(
                label,
                Citation(
                    label=label,
                    chunk_id=chunk.chunk_id,
                    document_id=chunk.document_id,
                    source_name=by_label[label].source_name,
                    page_start=chunk.page_start,
                    page_end=chunk.page_end,
                ),
            )
            kept += f"[{label}]"
        return match["space"] + kept if kept else ""

    text = _CITATION.sub(resolve, answer).strip()
    text = _WRAPPED.sub(r"\1", text)
    return CitationCheck(text, list(cited.values()), invalid)
