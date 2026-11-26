
from pathlib import Path
from uuid import uuid4
from functools import lru_cache

from fastapi import APIRouter, UploadFile, File, HTTPException

from backend.app.ingestion.ingestion_service import (
    DocumentIngestionService
)


router = APIRouter(prefix="/documents", tags=["Documents"])

UPLOAD_DIR = Path("data/uploads")
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)


@lru_cache
def get_ingestion_service():
    return DocumentIngestionService()


@router.post("/upload")
async def upload_document(file: UploadFile = File(...)):

    if not file.filename or Path(file.filename).suffix.lower() != ".pdf":
        raise HTTPException(
            status_code=400,
            detail="Only PDF files are supported"
        )

    document_id = str(uuid4())
    file_path = UPLOAD_DIR / f"{document_id}.pdf"

    try:
        content = await file.read()

        if not content or not content.startswith(b"%PDF-"):
            raise HTTPException(
                status_code=400,
                detail="Invalid PDF file"
            )

        if len(content) > 20 * 1024 * 1024:
            raise HTTPException(
                status_code=413,
                detail="PDF exceeds 20 MB limit"
            )

        file_path.write_bytes(content)

        service = get_ingestion_service()

        result = service.ingest_document(
            document_id=document_id,
            file_path=str(file_path)
        )

        return {
            "message": "Document uploaded and indexed successfully",
            "filename": file.filename,
            **result
        }

    except HTTPException:
        file_path.unlink(missing_ok=True)
        raise

    except Exception as error:
        file_path.unlink(missing_ok=True)

        raise HTTPException(
            status_code=500,
            detail=f"Document processing failed: {str(error)}"
        )

    finally:
        await file.close()
