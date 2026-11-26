
from backend.app.embeddings.embedding_service import EmbeddingService
from backend.app.retrieval.vector_store import VectorStore


class RetrievalService:

    def __init__(self):
        self.embedding_service = EmbeddingService()
        self.vector_store = VectorStore()

    def retrieve(
        self,
        question: str,
        top_k: int = 5,
        document_id: str | None = None
    ) -> list[dict]:

        if not question or not question.strip():
            raise ValueError("Question cannot be empty")

        if top_k <= 0:
            raise ValueError("top_k must be positive")

        # 1. Convert the question into an embedding
        query_embedding = self.embedding_service.generate_embedding(
            question
        )

        # 2. Search ChromaDB for similar chunks
        results = self.vector_store.search(
            query_embedding=query_embedding,
            top_k=top_k,
            document_id=document_id
        )

        # 3. Format the retrieved results
        retrieved_chunks = []

        for result in results:
            distance = result["distance"]

            retrieved_chunks.append({
                "chunk_id": result["chunk_id"],
                "text": result["text"],
                "document_id": result["metadata"]["document_id"],
                "page_number": result["metadata"]["page_number"],
                "distance": distance,
                "similarity": 1 - distance
            })

        return retrieved_chunks
