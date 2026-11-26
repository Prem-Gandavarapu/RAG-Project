
from backend.app.retrieval.vector_store import VectorStore


def test_add_and_search(tmp_path):

    store = VectorStore(
        persist_directory=str(tmp_path / "chroma")
    )

    chunks = [
        "Soil permeability describes water flow through soil.",
        "Concrete is a construction material.",
    ]

    embeddings = [
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
    ]

    store.add_chunks(
        document_id="doc_1",
        chunks=chunks,
        embeddings=embeddings,
        page_numbers=[1, 2]
    )

    results = store.search(
        query_embedding=[1.0, 0.0, 0.0],
        top_k=1
    )

    assert len(results) == 1
    assert results[0]["text"] == chunks[0]


def test_document_filter(tmp_path):

    store = VectorStore(
        persist_directory=str(tmp_path / "chroma")
    )

    store.add_chunks(
        "doc_1",
        ["Soil mechanics"],
        [[1.0, 0.0, 0.0]],
        [1]
    )

    store.add_chunks(
        "doc_2",
        ["Concrete technology"],
        [[0.0, 1.0, 0.0]],
        [1]
    )

    results = store.search(
        [1.0, 0.0, 0.0],
        top_k=5,
        document_id="doc_2"
    )

    assert len(results) == 1
    assert results[0]["metadata"]["document_id"] == "doc_2"


def test_delete_document(tmp_path):

    store = VectorStore(
        persist_directory=str(tmp_path / "chroma")
    )

    store.add_chunks(
        "doc_1",
        ["Test content"],
        [[1.0, 0.0, 0.0]],
        [1]
    )

    store.delete_document("doc_1")

    assert store.count() == 0
