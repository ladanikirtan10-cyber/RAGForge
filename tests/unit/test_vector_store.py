import numpy as np
import pytest

from rag_engine.vector_store import (
    IndexCorruptError,
    NumpyVectorStore,
    SearchFilter,
    VectorEntry,
    VectorStoreError,
    cosine_similarity,
)

MODEL = "model@1"


def entry(chunk, vector, document="d1", knowledge_base="kb1"):
    return VectorEntry(chunk, document, knowledge_base, np.array(vector, dtype=np.float32))


@pytest.fixture
def store():
    store = NumpyVectorStore(dimension=2, model_id=MODEL)
    store.add(
        [
            entry("east", [1, 0]),
            entry("north", [0, 2], document="d2"),
            entry("northeast", [3, 3], document="d2"),
            entry("west", [-1, 0], document="d3", knowledge_base="kb2"),
        ]
    )
    return store


def ids(hits):
    return [hit.chunk_id for hit in hits]


@pytest.mark.parametrize(
    ("a", "b", "expected"),
    [([1, 0], [5, 0], 1), ([1, 0], [0, 3], 0), ([1, 0], [-2, 0], -1), ([1, 1], [1, 0], 0.7071068)],
)
def test_cosine_similarity_of_known_angles(a, b, expected):
    assert cosine_similarity(np.array(a), np.array(b)) == pytest.approx(expected)


def test_cosine_similarity_needs_comparable_vectors_with_a_direction():
    with pytest.raises(VectorStoreError):
        cosine_similarity(np.array([1, 0]), np.array([1, 0, 0]))
    with pytest.raises(VectorStoreError):
        cosine_similarity(np.array([0, 0]), np.array([1, 0]))


def test_search_orders_by_cosine_similarity(store):
    hits = store.search(np.array([10, 0]), top_k=3)
    assert ids(hits) == ["east", "northeast", "north"]
    assert [hit.score for hit in hits] == pytest.approx([1, 0.7071068, 0], abs=1e-6)
    assert hits[1].document_id == "d2"


def test_top_k_may_exceed_the_index(store):
    assert len(store.search(np.array([1, 0]), top_k=99)) == 4
    with pytest.raises(ValueError):
        store.search(np.array([1, 0]), top_k=0)


def test_equal_scores_have_a_stable_order(store):
    store.add([entry(name, [0, -1]) for name in ("c", "a", "b")])
    assert ids(store.search(np.array([0, -1]), top_k=2)) == ["a", "b"]


def test_filters_restrict_the_search(store):
    def found(**restriction):
        return set(ids(store.search(np.array([1, 0]), 9, SearchFilter(**restriction))))

    assert found(knowledge_base_id="kb1") == {"east", "north", "northeast"}
    assert found(knowledge_base_id="kb1", document_ids=["d2"]) == {"north", "northeast"}
    assert found(document_ids=["d1", "d3"]) == {"east", "west"}
    assert found(knowledge_base_id="kb2", document_ids=["d1"]) == set()
    assert found(knowledge_base_id="unknown") == set()
    assert found(document_ids=[]) == set()


def test_empty_index_finds_nothing():
    assert NumpyVectorStore(2, MODEL).search(np.array([1, 0]), top_k=3) == []


def test_get_returns_the_normalised_vector(store):
    found = store.get("northeast")
    assert (found.document_id, found.knowledge_base_id) == ("d2", "kb1")
    np.testing.assert_allclose(found.vector, [0.7071068, 0.7071068], rtol=1e-6)
    assert store.get("missing") is None


def test_changing_a_returned_vector_leaves_the_index_alone(store):
    store.get("east").vector[:] = 0
    assert store.search(np.array([1, 0]), 1)[0].score == pytest.approx(1)


def test_delete_keeps_the_other_vectors_searchable(store):
    assert store.delete(["east", "missing"]) == 1
    assert len(store) == 3
    assert ids(store.search(np.array([1, 0]), 9)) == ["northeast", "north", "west"]
    assert store.get("west").document_id == "d3"
    store.add([entry("east", [0, 1])])
    assert store.get("east").vector[1] == pytest.approx(1)


def test_delete_by_document_and_knowledge_base(store):
    assert store.delete_where(SearchFilter(document_ids=["d2"])) == 2
    assert store.delete_where(SearchFilter(knowledge_base_id="kb2")) == 1
    assert ids(store.search(np.array([1, 0]), 9)) == ["east"]


def test_update_replaces_a_record(store):
    store.update([entry("east", [0, -1], document="d9")])
    assert len(store) == 4
    assert store.get("east").document_id == "d9"
    assert ids(store.search(np.array([0, -1]), 1)) == ["east"]
    with pytest.raises(VectorStoreError, match="missing"):
        store.update([entry("missing", [1, 0])])


@pytest.mark.parametrize(
    "bad",
    [
        [entry("new", [1, 2, 3])],
        [entry("new", [0, 0])],
        [entry("new", [np.nan, 1])],
        [entry("east", [1, 1])],
        [entry("new", [1, 1]), entry("new", [1, 1])],
        [entry("fine", [1, 1]), entry("new", [1, 2, 3])],
    ],
    ids=["dimension", "zero", "nan", "existing-id", "repeated-id", "second-of-two"],
)
def test_a_bad_batch_changes_nothing(store, bad):
    with pytest.raises(VectorStoreError):
        store.add(bad)
    assert len(store) == 4
    assert store.get("fine") is None


@pytest.mark.parametrize("query", [[1, 2, 3], [0, 0], [np.nan, 1]])
def test_bad_queries_are_refused(store, query):
    with pytest.raises(VectorStoreError):
        store.search(np.array(query), 1)


def test_agrees_with_a_plain_computation_after_random_edits():
    rng = np.random.default_rng(7)
    vectors = {f"c{n}": rng.normal(size=16) for n in range(500)}
    store = NumpyVectorStore(16, MODEL)
    store.add([entry(name, vector) for name, vector in vectors.items()])
    for name in rng.choice(list(vectors), 200, replace=False):
        store.delete([str(name)])
        del vectors[str(name)]
    query = rng.normal(size=16)
    exact = {
        name: float(v @ query / np.linalg.norm(v) / np.linalg.norm(query))
        for name, v in vectors.items()
    }
    expected = sorted(exact, key=lambda name: -exact[name])[:10]
    hits = store.search(query, 10)
    assert ids(hits) == expected
    assert [h.score for h in hits] == pytest.approx([exact[n] for n in expected], abs=1e-5)


def test_saved_index_loads_identically(store, tmp_path):
    path = tmp_path / "deep" / "index.npz"
    store.save(path)
    loaded = NumpyVectorStore.load(path, model_id=MODEL)
    query, only = np.array([1, 0.5]), SearchFilter(knowledge_base_id="kb1")
    assert loaded.search(query, 9, only) == store.search(query, 9, only)
    loaded.add([entry("new", [1, 1])])
    assert len(loaded) == 5
    assert [p.name for p in path.parent.iterdir()] == ["index.npz"]


def test_empty_index_survives_saving(tmp_path):
    NumpyVectorStore(7, MODEL).save(tmp_path / "i.npz")
    loaded = NumpyVectorStore.load(tmp_path / "i.npz", model_id=MODEL)
    assert (len(loaded), loaded.dimension) == (0, 7)


def test_an_index_of_another_model_is_not_loaded(store, tmp_path):
    store.save(tmp_path / "i.npz")
    with pytest.raises(VectorStoreError, match="model@1"):
        NumpyVectorStore.load(tmp_path / "i.npz", model_id="other@2")


def test_damaged_files_are_reported(store, tmp_path):
    path = tmp_path / "i.npz"
    store.save(path)
    data = bytearray(path.read_bytes())
    flipped = tmp_path / "flipped.npz"
    data[len(data) // 3] ^= 0xFF
    flipped.write_bytes(data)
    truncated = tmp_path / "truncated.npz"
    truncated.write_bytes(path.read_bytes()[:-60])
    foreign = tmp_path / "foreign.npz"
    np.savez(foreign, x=np.zeros(3))
    for broken in (flipped, truncated, foreign):
        with pytest.raises(IndexCorruptError):
            NumpyVectorStore.load(broken, model_id=MODEL)


def test_a_failed_save_keeps_the_previous_file(store, tmp_path, monkeypatch):
    path = tmp_path / "i.npz"
    store.save(path)
    before = path.read_bytes()

    def fail(*args, **kwargs):
        raise OSError("disk full")

    monkeypatch.setattr("os.fsync", fail)
    store.delete(["east"])
    with pytest.raises(OSError, match="disk full"):
        store.save(path)
    assert path.read_bytes() == before
    assert [p.name for p in tmp_path.iterdir()] == ["i.npz"]
