"""The benchmark dataset format, read from JSON and validated."""

import json
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

_BUNDLED = Path(__file__).parent


class DatasetError(ValueError):
    """The dataset is malformed, or does not fit the indexed documents."""


@dataclass(frozen=True, slots=True)
class Evidence:
    """A passage that supports the answer, quoted from a document.

    Quotes stay valid whatever the chunking settings, unlike chunk IDs.
    """

    document: str
    text: str


@dataclass(frozen=True, slots=True)
class BenchmarkQuestion:
    """A question and what a good system should find for it.

    Attributes:
        question_id: Unique within the dataset.
        question: The question.
        expected_answer: A reference answer, if there is one.
        evidence: Quotes that support the answer. Used first.
        relevant_chunk_ids: Used if there is no evidence.
        relevant_documents: Names or IDs of documents. Used if there is neither.
        answerable: False if the documents do not hold the answer and the system should say so.
    """

    question_id: str
    question: str
    expected_answer: str | None = None
    evidence: tuple[Evidence, ...] = ()
    relevant_chunk_ids: tuple[str, ...] = ()
    relevant_documents: tuple[str, ...] = ()
    answerable: bool = True


@dataclass(frozen=True, slots=True)
class BenchmarkDataset:
    """A named set of questions."""

    name: str
    questions: tuple[BenchmarkQuestion, ...]

    def to_dict(self) -> dict[str, Any]:
        """Return the dataset in the form :func:`parse_dataset` reads."""
        questions = [asdict(question) for question in self.questions]
        for question in questions:
            question["id"] = question.pop("question_id")
            question["evidence"] = list(question["evidence"])
            question["relevant_chunk_ids"] = list(question["relevant_chunk_ids"])
            question["relevant_documents"] = list(question["relevant_documents"])
        return {"name": self.name, "questions": questions}


def bundled_datasets() -> list[str]:
    """Return the names of the datasets that come with the project."""
    return sorted(path.stem for path in _BUNDLED.glob("*.json"))


def load_dataset(source: str | Path) -> BenchmarkDataset:
    """Read a dataset file, or a bundled dataset by name.

    Raises:
        DatasetError: If it does not exist or is malformed.
    """
    if isinstance(source, str) and source in bundled_datasets():
        source = _BUNDLED / f"{source}.json"
    try:
        return parse_dataset(json.loads(Path(source).read_text(encoding="utf-8")))
    except OSError as error:
        raise DatasetError(f"The dataset {source} cannot be read.") from error
    except json.JSONDecodeError as error:
        raise DatasetError(f"The dataset is not valid JSON: {error}") from error


def parse_dataset(data: Any) -> BenchmarkDataset:  # noqa: ANN401 - decoded JSON
    """Validate a decoded dataset.

    Raises:
        DatasetError: If it is malformed.
    """
    if not isinstance(data, dict) or not isinstance(data.get("name"), str):
        raise DatasetError("A dataset is an object with a name and questions.")
    items = data.get("questions")
    if not isinstance(items, list) or not items:
        raise DatasetError("The dataset has no questions.")
    questions = tuple(_parse_question(item, number) for number, item in enumerate(items, 1))
    counts = Counter(question.question_id for question in questions)
    if repeated := [question_id for question_id, count in counts.items() if count > 1]:
        raise DatasetError(f"Question IDs are repeated: {', '.join(sorted(repeated))}.")
    return BenchmarkDataset(data["name"], questions)


def _parse_question(item: Any, number: int) -> BenchmarkQuestion:  # noqa: ANN401
    where = f"Question {number}"
    if not isinstance(item, dict):
        raise DatasetError(f"{where} is not an object.")
    text = item.get("question")
    if not isinstance(text, str) or not text.strip():
        raise DatasetError(f"{where} has no text.")
    expected = item.get("expected_answer")
    if expected is not None and not isinstance(expected, str):
        raise DatasetError(f"{where}: the expected answer must be text.")
    quotes = item.get("evidence", [])
    if not isinstance(quotes, list) or not all(_is_quote(quote) for quote in quotes):
        raise DatasetError(f"{where}: each piece of evidence needs a document and a text.")
    question = BenchmarkQuestion(
        question_id=str(item.get("id", number)),
        question=text.strip(),
        expected_answer=expected,
        evidence=tuple(Evidence(quote["document"], quote["text"]) for quote in quotes),
        relevant_chunk_ids=_strings(item, "relevant_chunk_ids", where),
        relevant_documents=_strings(item, "relevant_documents", where),
        answerable=item.get("answerable", True) is not False,
    )
    labels = question.evidence or question.relevant_chunk_ids or question.relevant_documents
    if question.answerable and not labels:
        raise DatasetError(f"{where} names nothing relevant, and is not marked unanswerable.")
    if labels and not question.answerable:
        raise DatasetError(f"{where} is marked unanswerable but names something relevant.")
    return question


def _is_quote(quote: Any) -> bool:  # noqa: ANN401
    return isinstance(quote, dict) and all(
        isinstance(quote.get(key), str) and quote[key].strip() for key in ("document", "text")
    )


def _strings(item: dict[str, Any], key: str, where: str) -> tuple[str, ...]:
    values = item.get(key, [])
    if not isinstance(values, list) or not all(isinstance(value, str) for value in values):
        raise DatasetError(f"{where}: {key} must be a list of texts.")
    return tuple(dict.fromkeys(values))
