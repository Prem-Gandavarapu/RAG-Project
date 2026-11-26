
from pathlib import Path
import fitz


def extract_pdf_text(file_path: str) -> list[dict]:
    """
    Extract text from a PDF document page by page.
    """

    pages = []

    pdf = fitz.open(file_path)

    try:
        for page_number, page in enumerate(pdf, start=1):
            text = page.get_text("text").strip()

            if text:
                pages.append({
                    "page_number": page_number,
                    "text": text
                })

    finally:
        pdf.close()

    return pages
