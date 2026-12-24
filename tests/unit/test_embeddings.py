import threading

import numpy as np
import pytest

from rag_engine.embeddings import EmbeddingEngine, EmbeddingError, normalize_rows

MINILM = "sentence-transformers/all-MiniLM-L6-v2"


def test_normalizes_each_row_to_unit_length():
    result = normalize_rows(np.array([[3.0, 4.0], [0.0, 2.0]]))
    np.testing.assert_allclose(result, [[0.6, 0.8], [0.0, 1.0]])
    assert result.dtype == np.float32


@pytest.mark.parametrize(
    "rows", [[[0.0, 0.0]], [[np.nan, 1.0]], [[np.inf, 1.0]]], ids=["zero", "nan", "inf"]
)
def test_refuses_vectors_without_a_direction(rows):
    with pytest.raises(EmbeddingError):
        normalize_rows(np.array(rows))


class RecordingModel:
    """Stands in for the sentence-transformers model at the point where we call it."""

    max_seq_length = 8

    def __init__(self, width=3):
        self.width = width
        self.batches = []

    def encode(self, texts, **options):
        self.batches.append(list(texts))
        return np.array([[len(text) + 1.0, *[1.0] * (self.width - 1)] for text in texts])

    def get_embedding_dimension(self):
        return 3


def engine_with(model, name="some/model", **options):
    return EmbeddingEngine(name, loader=lambda _: (model, "rev1"), **options)


def test_batches_and_returns_vectors_in_input_order():
    model = RecordingModel()
    texts = ["a", "bbbb", "cc", "ddddd", "e"]
    vectors = engine_with(model, batch_size=2).embed_documents(texts)
    assert [len(batch) for batch in model.batches] == [2, 2, 1]
    expected = [[len(t) + 1.0, 1.0, 1.0] for t in texts]
    np.testing.assert_allclose(vectors, normalize_rows(np.array(expected)))


def test_no_texts_give_an_empty_matrix_of_the_right_width():
    assert engine_with(RecordingModel()).embed_documents([]).shape == (0, 3)


def test_blank_text_is_refused():
    with pytest.raises(EmbeddingError):
        engine_with(RecordingModel()).embed_documents(["ok", "  "])


def test_a_model_returning_another_dimension_is_an_error():
    with pytest.raises(EmbeddingError, match="dimension"):
        engine_with(RecordingModel(width=4)).embed_documents(["a"])


def test_bge_queries_get_their_instruction_and_documents_do_not():
    model = RecordingModel()
    engine = engine_with(model, name="BAAI/bge-small-en-v1.5")
    engine.embed_query("oil")
    engine.embed_documents(["oil"])
    assert model.batches == [
        ["Represent this sentence for searching relevant passages: oil"],
        ["oil"],
    ]


def test_loads_the_model_once_even_from_many_threads():
    loads = []

    def loader(name):
        loads.append(name)
        return RecordingModel(), "rev1"

    engine = EmbeddingEngine("m", loader=loader)
    assert loads == []
    threads = [threading.Thread(target=engine.embed_query, args=("x",)) for _ in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert loads == ["m"]
    assert engine.model_id == "m@rev1"


def test_loading_failure_is_reported_as_an_embedding_error():
    def loader(name):
        raise OSError("no network")

    with pytest.raises(EmbeddingError, match="could not be loaded"):
        EmbeddingEngine("m", loader=loader).embed_query("x")


@pytest.fixture(scope="module")
def minilm():
    return EmbeddingEngine(MINILM)


@pytest.mark.model
def test_real_model_ranks_the_related_sentence_first(minilm):
    query = minilm.embed_query("How often should the robot be lubricated?")
    passages = minilm.embed_documents(
        ["The meal allowance is 45 euros.", "Apply oil to the arm every 500 hours."]
    )
    assert passages.shape == (2, 384)
    np.testing.assert_allclose(np.linalg.norm(passages, axis=1), 1, atol=1e-5)
    scores = passages @ query
    assert scores[1] > scores[0] + 0.2


@pytest.mark.model
def test_real_model_reports_its_limits(minilm):
    assert (minilm.dimension, minilm.max_tokens) == (384, 256)
    short, long = minilm.count_tokens(["hello world", "word " * 1000])
    assert short == 4  # two words between the [CLS] and [SEP] markers
    assert long == 1002
    assert minilm.model_id.startswith(MINILM + "@")
    assert len(minilm.model_id.split("@")[1]) == 12
