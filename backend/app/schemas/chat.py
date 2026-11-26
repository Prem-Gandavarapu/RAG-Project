
from pydantic import BaseModel, Field


class ChatRequest(BaseModel):
    question: str = Field(
        ...,
        min_length=1,
        description="User question"
    )

    top_k: int = Field(
        default=5,
        ge=1,
        le=10
    )

    document_id: str | None = Field(
    default=None,
    description="Optional document ID to search within"
    )


class SourceResponse(BaseModel):
    document_id: str
    page_number: int
    chunk_id: str
    text: str
    similarity: float


class ChatResponse(BaseModel):
    question: str
    answer: str
    sources: list[SourceResponse]
