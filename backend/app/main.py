from fastapi import FastAPI
from backend.app.api.documents import router as documents_router
from backend.app.api.chat import router as chat_router

app = FastAPI(
    title="DocuChat API",
    description="Local RAG-based document chatbot",
    version="0.1.0"
)


@app.get("/")
async def home():
    return {
        "message": "Welcome to DocuChat!",
        "status": "running"
    }


@app.get("/health")
async def health():
    return {"status": "healthy"}

app.include_router(
    documents_router,
    prefix="/api/v1"
)

app.include_router(
    chat_router,
    prefix="/api/v1"
)