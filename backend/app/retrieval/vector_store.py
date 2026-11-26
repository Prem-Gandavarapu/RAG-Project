
import chromadb
from pathlib import Path


class VectorStore:

    def __init__(self, persist_directory="data/chroma"):

        Path(persist_directory).mkdir(
            parents=True,
            exist_ok=True
        )

        self.client = chromadb.PersistentClient(
            path=persist_directory
        )

        self.collection = self.client.get_or_create_collection(
            name="docuchat_documents",
            metadata={"hnsw:space": "cosine"}
        )

    def add_chunks(
        self,
        document_id: str,
        chunks: list[str],
        embeddings: list[list[float]],
        page_numbers: list[int]
    ):

        if not (len(chunks) == len(embeddings) == len(page_numbers)):
            raise ValueError("Input lists must have equal lengths")

        if not chunks:
            return

        ids = [
            f"{document_id}_chunk_{i}"
            for i in range(len(chunks))
        ]

        metadatas = [
            {
                "document_id": document_id,
                "page_number": page_numbers[i]
            }
            for i in range(len(chunks))
        ]

        self.collection.upsert(
            ids=ids,
            documents=chunks,
            embeddings=embeddings,
            metadatas=metadatas
        )

    def search(
        self,
        query_embedding: list[float],
        top_k: int = 5,
        document_id: str | None = None
    ):

        if top_k <= 0:
            raise ValueError("top_k must be positive")

        if not self.collection.count():
            return []

        filters = (
            {"document_id": document_id}
            if document_id
            else None
        )

        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=min(top_k, self.collection.count()),
            where=filters
        )

        matches = []

        for i in range(len(results["ids"][0])):
            matches.append({
                "chunk_id": results["ids"][0][i],
                "text": results["documents"][0][i],
                "metadata": results["metadatas"][0][i],
                "distance": results["distances"][0][i]
            })

        return matches

    def delete_document(self, document_id: str):

        self.collection.delete(
            where={"document_id": document_id}
        )

    def count(self) -> int:
        return self.collection.count()
