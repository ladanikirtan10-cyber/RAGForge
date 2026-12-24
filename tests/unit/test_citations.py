import pytest

from rag_engine.generation import ContextConfig, build_context, check_citations
from rag_engine.reranking import RankedPassage
from tests.factories import make_candidate, make_chunk


@pytest.fixture
def context():
    chunks = [
        make_chunk("a", "Oil the arm.", page=3),
        make_chunk("b", "Meals cost 45 euros.", document="d2"),
    ]
    passages = [RankedPassage(make_candidate(n, c), n, None) for n, c in enumerate(chunks, 1)]
    return build_context(
        passages, ContextConfig(), lambda texts: [5 for _ in texts], {"d1": "h.pdf", "d2": "n.txt"}
    )


def test_maps_labels_to_the_passages_that_were_sent(context):
    checked = check_citations("Oil it [1]. Meals cost 45 euros [2].", context)
    assert checked.text == "Oil it [1]. Meals cost 45 euros [2]."
    assert [
        (c.label, c.chunk_id, c.document_id, c.source_name, c.page_start) for c in checked.citations
    ] == [
        (1, "a", "d1", "h.pdf", 3),
        (2, "b", "d2", "n.txt", None),
    ]
    assert checked.invalid_labels == []


def test_removes_invented_citations(context):
    checked = check_citations("Oil it [7]. Also [1, 9]. And [0].", context)
    assert checked.text == "Oil it. Also [1]. And."
    assert [c.label for c in checked.citations] == [1]
    assert checked.invalid_labels == [7, 9, 0]


@pytest.mark.parametrize(
    ("answer", "text"),
    [
        ("x [1][2]", "x [1][2]"),
        ("[Oil it.] [1]", "Oil it. [1]"),
        ("[Oil it][1]", "Oil it[1]"),
        ("x [1,2]", "x [1][2]"),
        ("x [1; 2]", "x [1][2]"),
        ("x [1] and [2]", "x [1] and [2]"),
        ("x [Passage 1]", "x [1]"),
        ("x [passages 1 and 2]", "x [1][2]"),
        ('x [id="2"]', "x [2]"),
        ('x <passage id="2">', "x [2]"),
        ("hours[1].", "hours[1]."),
        ("x [1]\u30102\u3011", "x [1][2]"),
    ],
)
def test_understands_the_forms_models_actually_write(context, answer, text):
    assert check_citations(answer, context).text == text


@pytest.mark.parametrize("answer", ["see [note]", "in [2024 report]", "[]", "(1)"])
def test_other_brackets_are_not_citations(context, answer):
    checked = check_citations(answer, context)
    assert (checked.text, checked.citations, checked.invalid_labels) == (answer, [], [])


def test_each_passage_is_listed_once_in_order_of_appearance(context):
    checked = check_citations("b [2] a [1] b [2]", context)
    assert [c.label for c in checked.citations] == [2, 1]
