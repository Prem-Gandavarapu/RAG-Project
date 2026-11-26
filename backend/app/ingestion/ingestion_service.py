
from backend.app.ingestion.document_loader import extract_pdf_text
from backend.app.ingestion.chunker import chunk_text
from backend.app.embeddings.embedding_service import EmbeddingService
from backend.app.retrieval.vector_store import VectorStore


class DocumentIngestionService:

    def __init__(self):
        self.embedding_service = EmbeddingService()
        self.vector_store = VectorStore()

    def ingest_document(
        self,
        document_id: str,
        file_path: str
    ) -> dict:

        # 1. Extract PDF text page by page
        pages = extract_pdf_text(file_path)

        if not pages:
            raise ValueError("No readable text found in PDF")

        all_chunks = []
        page_numbers = []

        # 2. Split each page into chunks
        for page in pages:

            chunks = chunk_text(
                page["text"],
                chunk_size=700,
                overlap=100
            )

            for chunk in chunks:
                all_chunks.append(chunk)
                page_numbers.append(page["page_number"])

        if not all_chunks:
            raise ValueError("No text chunks generated")

        # 3. Generate embeddings
        embeddings = self.embedding_service.generate_embeddings(
            all_chunks
        )

        # 4. Store chunks and embeddings
        self.vector_store.add_chunks(
            document_id=document_id,
            chunks=all_chunks,
            embeddings=embeddings,
            page_numbers=page_numbers
        )

        # 5. Return processing information
        return {
            "document_id": document_id,
            "total_pages": len(pages),
            "total_chunks": len(all_chunks),
            "embedding_dimensions": len(embeddings[0]),
            "status": "completed"
        }
