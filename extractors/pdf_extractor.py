"""
PDF Text Extractor
Uses PyMuPDF (fitz) to extract text from PDF files with layout preservation.
"""

import fitz  # PyMuPDF
import logging

logger = logging.getLogger(__name__)


def extract_text_from_pdf(file_bytes: bytes) -> str:
    """
    Extract text from a PDF file.

    Args:
        file_bytes: Raw bytes of the PDF file.

    Returns:
        Extracted text as a string.
    """
    try:
        doc = fitz.open(stream=file_bytes, filetype="pdf")
        text_parts = []

        for page_num, page in enumerate(doc, start=1):
            logger.info(f"Extracting text from PDF page {page_num}/{len(doc)}")
            page_text = page.get_text("text")
            if page_text.strip():
                text_parts.append(page_text)

        doc.close()

        full_text = "\n\n".join(text_parts)
        logger.info(f"PDF extraction complete: {len(full_text)} characters extracted")
        return full_text

    except Exception as e:
        logger.error(f"PDF extraction failed: {str(e)}")
        raise ValueError(f"Failed to extract text from PDF: {str(e)}")
