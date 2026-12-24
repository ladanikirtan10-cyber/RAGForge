import math

import pytest

from rag_engine.retrieval.bm25 import BM25Index
from rag_engine.retrieval.tokenizer import tokenize


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Robot ARM", ["robot", "arm"]),
        ("na\u00efve \uff21\uff22\uff23", ["na\u00efve", "abc"]),
        ("Error E-104.", ["error", "e-104", "e", "104"]),
        ("see foo_bar.baz()", ["see", "foo_bar.baz", "foo", "bar", "baz"]),
        ("don't", ["don't"]),
        ("3.5 kg", ["3.5", "3", "5", "kg"]),
        ("-- ... !", []),
        ("\u6771\u4eac\u90fd", ["\u6771\u4eac", "\u4eac\u90fd"]),
    ],
)
def test_tokenize(text, expected):
    assert tokenize(text) == expected


def scores(index, query, **options):
    return {hit.chunk_id: hit.score for hit in index.search(query, 10, **options)}


def test_scores_match_the_formula_worked_out_by_hand():
    index = BM25Index(k1=1.5, b=0.75)
    index.add([("a", "d1", "cat cat dog"), ("b", "d1", "dog"), ("c", "d2", "bird fish")])
    # N = 3, average length = 2. "cat" is in 1 chunk, "dog" in 2.
    idf_cat = math.log(1 + (3 - 1 + 0.5) / (1 + 0.5))
    idf_dog = math.log(1 + (3 - 2 + 0.5) / (2 + 0.5))
    norm_a = 1.5 * (1 - 0.75 + 0.75 * 3 / 2)
    norm_b = 1.5 * (1 - 0.75 + 0.75 * 1 / 2)
    expected_a = idf_cat * 2 * 2.5 / (2 + norm_a) + idf_dog * 1 * 2.5 / (1 + norm_a)
    expected_b = idf_dog * 1 * 2.5 / (1 + norm_b)

    assert scores(index, "cat dog") == pytest.approx({"a": expected_a, "b": expected_b})


def test_explains_how_much_each_term_contributed():
    index = BM25Index()
    index.add([("a", "d", "oil the arm"), ("b", "d", "paint")])
    [hit] = index.search("oil arm zebra", 5)
    assert set(hit.term_scores) == {"oil", "arm"}
    assert sum(hit.term_scores.values()) == pytest.approx(hit.score)


def test_finds_exact_codes_names_and_rare_words():
    index = BM25Index()
    index.add(
        [
            ("codes", "d", "Error E-104 means the joint is overheating."),
            ("other", "d", "Error E-221 means an encoder mismatch."),
            ("name", "d", "Contact Ingrid Solheim about errors."),
            ("rare", "d", "Avoid singularities near the joint."),
        ]
    )
    assert index.search("What is E-104?", 1)[0].chunk_id == "codes"
    assert index.search("solheim", 1)[0].chunk_id == "name"
    assert index.search("singularities", 1)[0].chunk_id == "rare"
    assert index.search("nonexistent", 1) == []


def test_common_words_do_not_match_unless_the_query_has_nothing_else():
    index = BM25Index()
    index.add([("a", "d", "the who and the what"), ("b", "d", "arm of the robot")])
    assert list(scores(index, "what is the robot")) == ["b"]
    assert "a" in scores(index, "the who")


def test_b_controls_length_normalisation_and_k1_saturation():
    chunks = [("short", "d", "oil"), ("long", "d", "oil " + "filler " * 20), ("x", "d", "y")]
    flat, normalised = BM25Index(b=0), BM25Index(b=1)
    binary = BM25Index(k1=0)
    for index in (flat, normalised, binary):
        index.add(chunks)
        index.add([("repeated", "d", "oil oil oil")])
    assert scores(flat, "oil")["short"] == pytest.approx(scores(flat, "oil")["long"])
    assert scores(normalised, "oil")["short"] > scores(normalised, "oil")["long"]
    assert scores(binary, "oil")["repeated"] == pytest.approx(scores(binary, "oil")["short"])


def test_repeating_a_query_word_does_not_change_the_order_of_magnitude():
    index = BM25Index()
    index.add([("a", "d", "oil"), ("b", "d", "paint")])
    assert scores(index, "oil oil") == scores(index, "oil")


def test_removed_chunks_leave_no_trace_in_the_statistics():
    chunks = [("a", "d1", "oil arm"), ("b", "d1", "oil"), ("c", "d2", "paint the wall blue")]
    edited, fresh = BM25Index(), BM25Index()
    edited.add([*chunks, ("gone", "d3", "oil oil oil long text here")])
    edited.remove_document("d3")
    fresh.add(chunks)
    assert scores(edited, "oil paint") == pytest.approx(scores(fresh, "oil paint"))
    assert len(edited) == 3


def test_filter_by_document_keeps_the_scores():
    index = BM25Index()
    index.add([("a", "d1", "oil arm"), ("b", "d2", "oil")])
    everything = scores(index, "oil")
    assert scores(index, "oil", document_ids={"d2"}) == {"b": everything["b"]}
    assert scores(index, "oil", document_ids=set()) == {}


def test_ties_are_ordered_by_id_and_top_k_is_respected():
    index = BM25Index()
    index.add([(name, "d", "oil") for name in "cab"])
    assert [hit.chunk_id for hit in index.search("oil", 2)] == ["a", "b"]


def test_empty_index_and_text_without_words():
    index = BM25Index()
    assert index.search("oil", 5) == []
    index.add([("a", "d", "---")])
    assert index.search("oil", 5) == []
    assert index.search("???", 5) == []


def test_rejects_bad_parameters_and_repeated_ids():
    for options in ({"k1": -1}, {"b": -0.1}, {"b": 1.1}):
        with pytest.raises(ValueError):
            BM25Index(**options)
    index = BM25Index()
    index.add([("a", "d", "x")])
    with pytest.raises(ValueError):
        index.add([("a", "d", "y")])
    with pytest.raises(ValueError):
        index.search("x", 0)
