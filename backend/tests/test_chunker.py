
from backend.app.ingestion.chunker import chunk_text


def test_empty_text():
    assert chunk_text("") == []


def test_single_chunk():
    text = " ".join(["hello"] * 100)

    chunks = chunk_text(text, chunk_size=700)

    assert len(chunks) == 1


def test_multiple_chunks():
    text = " ".join(["hello"] * 1500)

    chunks = chunk_text(
        text,
        chunk_size=700,
        overlap=100
    )

    assert len(chunks) == 3


def test_overlap():
    text = " ".join(str(i) for i in range(1500))

    chunks = chunk_text(
        text,
        chunk_size=700,
        overlap=100
    )

    first_words = chunks[0].split()
    second_words = chunks[1].split()

    assert first_words[-100:] == second_words[:100]
