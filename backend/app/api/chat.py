
from fastapi import APIRouter, HTTPException

from backend.app.schemas.chat import ChatRequest, ChatResponse
from backend.app.retrieval.retrieval_service import RetrievalService
from backend.app.generation.generation_service import GenerationService


router = APIRouter(prefix="/chat", tags=["Chat"])


# Initialize services
retrieval_service = RetrievalService()
generation_service = GenerationService()


@router.post("/ask", response_model=ChatResponse)
async def ask_question(request: ChatRequest):

    try:
        # 1. Retrieve relevant document chunks
        retrieved_chunks = retrieval_service.retrieve(
                question=request.question,
                top_k=request.top_k,
                document_id=request.document_id
        )

        # 2. Generate an answer using retrieved context
        answer = generation_service.generate_answer(
            question=request.question,
            context=retrieved_chunks
        )

        # 3. Prepare source information
        sources = [
            {
                "document_id": chunk["document_id"],
                "page_number": chunk["page_number"],
                "chunk_id": chunk["chunk_id"],
                "text": chunk["text"],
                "similarity": chunk["similarity"]
            }
            for chunk in retrieved_chunks
        ]

        # 4. Return the final response
        return ChatResponse(
            question=request.question,
            answer=answer,
            sources=sources
        )

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=f"Chat processing failed: {str(error)}"
        )
