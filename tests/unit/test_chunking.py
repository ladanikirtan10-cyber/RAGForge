import itertools
import re

import pytest

from rag_engine.chunking import ChunkingConfig, ChunkingStrategy, chunk_document
from rag_engine.chunking.sentences import split_sentences
from rag_engine.ingestion import DocumentFormat, DocumentMetadata, IngestedDocument, TextSegment
from tests.fakes import WordHashEmbedder

FIXED, SLIDING, RECURSIVE, SEMANTIC = (
    ChunkingStrategy.FIXED,
    ChunkingStrategy.SLIDING,
    ChunkingStrategy.RECURSIVE,
    ChunkingStrategy.SEMANTIC,
)


def document(text, segments=None):
    return IngestedDocument(
        document_id="doc-1",
        filename="a.txt",
        format=DocumentFormat.TXT,
        size_bytes=1,
        sha256="0" * 64,
        text=text,
        segments=segments or (TextSegment(0, len(text)),),
        metadata=DocumentMetadata(),
    )


def chunk(text, strategy, size, overlap=0, **options):
    config = ChunkingConfig(strategy, chunk_size=size, overlap=overlap, **options)
    return chunk_document(
        document(text), config, knowledge_base_id="kb-1", embed=WordHashEmbedder().embed_documents
    )


PROSE = (
    "The arm needs oil. It is applied every month by a trained technician.\n\n"
    "Travel is booked by the office. Trains are preferred. Flights need approval first.\n"
    "Meals are paid.\n\n" + "Security incidents are reported within one hour. " * 12
)
TEXTS = {
    "prose": PROSE,
    "one-long-word": "x" * 1000,
    "no-spaces-cjk": "\u65e5\u672c\u8a9e\u306e\u6587\u66f8\u3002" * 80,
    "short": "tiny",
    "exactly-one-chunk": "a" * 100,
    "table-rows": "\n".join(f"part: P-{n} | stock: {n}" for n in range(60)),
    "long-word-among-short": "aa bb " * 30 + "z" * 350 + " cc dd" * 30,
}


@pytest.mark.parametrize("text", TEXTS.values(), ids=TEXTS.keys())
@pytest.mark.parametrize(
    ("strategy", "overlap"),
    [(FIXED, 0), (SLIDING, 30), (SLIDING, 50), (RECURSIVE, 0), (RECURSIVE, 30), (SEMANTIC, 0)],
)
def test_every_strategy_keeps_its_promises(text, strategy, overlap):
    chunks = chunk(text, strategy, 100, overlap)
    covered = bytearray(len(text))
    for number, item in enumerate(chunks):
        assert item.index == number
        assert item.text == text[item.char_start : item.char_end]
        assert item.text == item.text.strip()
        assert 0 < len(item.text) <= 100
        covered[item.char_start : item.char_end] = b"\x01" * len(item.text)
    lost = [text[i] for i, seen in enumerate(covered) if not seen and not text[i].isspace()]
    assert lost == []
    for before, after in itertools.pairwise(chunks):
        assert after.char_start > before.char_start
        assert after.char_end > before.char_end
        assert before.char_end - after.char_start <= overlap


def test_fixed_chunks_break_between_words():
    chunks = chunk("alpha beta gamma delta epsilon", FIXED, 20)
    assert [c.text for c in chunks] == ["alpha beta gamma", "delta epsilon"]


def test_sliding_chunks_repeat_whole_words():
    chunks = chunk("one two three four five six seven", SLIDING, 20, 10)
    assert [c.text for c in chunks] == ["one two three four", "four five six seven"]


def test_recursive_prefers_paragraphs_then_lines_then_sentences():
    text = "Short one.\n\nSecond paragraph here.\n\nThird is long. It has two sentences in it."
    assert [c.text for c in chunk(text, RECURSIVE, 36)] == [
        "Short one.\n\nSecond paragraph here.",
        "Third is long.",
        "It has two sentences in it.",
    ]
    assert [c.text for c in chunk("row one: a\nrow two: b\nrow three: c", RECURSIVE, 22)] == [
        "row one: a\nrow two: b",
        "row three: c",
    ]


def test_recursive_overlap_starts_each_chunk_with_the_end_of_the_last():
    first, second, *_ = chunk(PROSE, RECURSIVE, 120, 40)
    assert second.char_start < first.char_end
    assert first.text.endswith(second.text[: first.char_end - second.char_start])


def test_semantic_breaks_where_the_topic_changes():
    text = (
        "The robot arm uses oil. Robot arm oil is changed monthly. Old robot arm oil is waste. "
        "Paris hotel prices rose. A Paris hotel includes breakfast. Book a Paris hotel early."
    )
    chunks = chunk(text, SEMANTIC, 400)
    assert len(chunks) == 2
    assert chunks[0].text.endswith("Old robot arm oil is waste.")
    assert chunks[1].text.startswith("Paris hotel prices rose.")


def test_semantic_percentile_controls_how_often_it_breaks():
    few = chunk(PROSE, SEMANTIC, 400, breakpoint_percentile=99)
    many = chunk(PROSE, SEMANTIC, 400, breakpoint_percentile=30)
    assert len(many) > len(few)


def test_semantic_needs_an_embedder():
    config = ChunkingConfig(SEMANTIC, chunk_size=100)
    with pytest.raises(ValueError, match="embed"):
        chunk_document(document("a b"), config, knowledge_base_id="kb-1")


def test_chunks_know_their_pages_and_origin():
    text = "a" * 30 + "\n\n" + "b" * 30 + "\n\n" + "c" * 10
    pages = (TextSegment(0, 30, 1), TextSegment(32, 62, 2), TextSegment(64, 74, 5))
    config = ChunkingConfig(RECURSIVE, chunk_size=45)
    chunks = chunk_document(document(text, pages), config, knowledge_base_id="kb-1")
    assert [(c.page_start, c.page_end) for c in chunks] == [(1, 1), (2, 5)]
    assert {(c.document_id, c.knowledge_base_id, c.strategy) for c in chunks} == {
        ("doc-1", "kb-1", RECURSIVE)
    }
    assert chunks[0].created_at.tzinfo is not None


def test_ids_are_stable_for_the_same_settings_and_unique_otherwise():
    def ids(size):
        return [c.chunk_id for c in chunk(PROSE, FIXED, size)]

    assert ids(100) == ids(100)
    assert len(set(ids(100) + ids(120))) == len(ids(100)) + len(ids(120))


@pytest.mark.parametrize(
    "options",
    [
        {"strategy": RECURSIVE, "chunk_size": 0},
        {"strategy": RECURSIVE, "chunk_size": 19},
        {"strategy": RECURSIVE, "chunk_size": 100_000},
        {"strategy": SLIDING, "chunk_size": 100, "overlap": -1},
        {"strategy": SLIDING, "chunk_size": 100, "overlap": 51},
        {"strategy": FIXED, "chunk_size": 100, "overlap": 10},
        {"strategy": SEMANTIC, "chunk_size": 100, "overlap": 10},
        {"strategy": SEMANTIC, "chunk_size": 100, "breakpoint_percentile": 100},
    ],
)
def test_rejects_unusable_settings(options):
    with pytest.raises(ValueError):
        ChunkingConfig(**options)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("One. Two! Three? Four", ["One.", "Two!", "Three?", "Four"]),
        (
            "Dr. Smith paid 3.5 euros, e.g. For tea. Done.",
            ["Dr. Smith paid 3.5 euros, e.g. For tea.", "Done."],
        ),
        ("See fig. 3 for J. Doe. Next.", ["See fig. 3 for J. Doe.", "Next."]),
        ("It ends... then goes on. New.", ["It ends... then goes on.", "New."]),
        ('He said "stop." Then left.', ['He said "stop."', "Then left."]),
        ("Heading\n\nBody text\nwraps here.", ["Heading", "Body text\nwraps here."]),
        ("\u7d42\u308f\u308a\u3002\u6b21\u3002", ["\u7d42\u308f\u308a\u3002", "\u6b21\u3002"]),
    ],
)
def test_sentence_splitting(text, expected):
    spans = split_sentences(text)
    assert [text[start:end].strip() for start, end in spans] == expected
    assert "".join(text[start:end] for start, end in spans) == text


@pytest.mark.parametrize("strategy", [FIXED, RECURSIVE])
def test_long_documents_are_chunked_quickly(strategy):
    text = re.sub("x", "word ", "x" * 1_000_000)
    assert len(chunk(text, strategy, 800)) > 5_000
