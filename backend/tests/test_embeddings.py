
from backend.app.embeddings.embedding_service import EmbeddingService


def test_embedding_generation():
    service = EmbeddingService()

    vector = service.generate_embedding(
        "Soil permeability determines water flow through soil."
    )

    assert len(vector) == 384
    assert all(isinstance(value, float) for value in vector)


def test_empty_text():
    service = EmbeddingService()

    try:
        service.generate_embedding("")
        assert False, "Expected ValueError"
    except ValueError:
        pass


def test_multiple_embeddings():
    service = EmbeddingService()

    vectors = service.generate_embeddings([
        "Soil permeability",
        "Concrete strength"
    ])

    assert len(vectors) == 2
    assert len(vectors[0]) == 384
