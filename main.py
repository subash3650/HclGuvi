"""
AI-Powered Document Analysis & Extraction API
FastAPI application that accepts PDF, DOCX, and image files,
extracts text, and uses Gemini AI for summarization, entity extraction,
and sentiment analysis.
"""

import os
import time
import logging
from fastapi import FastAPI, UploadFile, File, Header, HTTPException
from fastapi.responses import JSONResponse
from dotenv import load_dotenv

from extractors.pdf_extractor import extract_text_from_pdf
from extractors.docx_extractor import extract_text_from_docx
from extractors.image_extractor import extract_text_from_image
from analyzers.ai_analyzer import analyze_text

# Load environment variables
load_dotenv()

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)

# API Key from environment
API_KEY = os.getenv("API_KEY", "subash123")

# Supported file extensions
SUPPORTED_EXTENSIONS = {
    ".pdf": "pdf",
    ".docx": "docx",
    ".png": "image",
    ".jpg": "image",
    ".jpeg": "image",
    ".tiff": "image",
    ".bmp": "image",
    ".webp": "image",
}

# FastAPI app
app = FastAPI(
    title="AI Document Analysis API",
    description="Intelligent document processing system that extracts, analyzes, and summarizes content from PDF, DOCX, and image files.",
    version="1.0.0",
)


# ─── Helper Functions ────────────────────────────────────────────────────────


def validate_api_key(authorization: str | None) -> None:
    """Validate the Bearer token from Authorization header."""
    if not authorization or not authorization.startswith("Bearer "):
        raise HTTPException(status_code=401, detail="Unauthorized")

    token = authorization.replace("Bearer ", "").strip()
    if token != API_KEY:
        raise HTTPException(status_code=401, detail="Unauthorized")


def detect_file_type(filename: str) -> str:
    """
    Detect file type from filename extension.
    Returns: 'pdf', 'docx', or 'image'.
    Raises HTTPException if unsupported.
    """
    if not filename:
        raise HTTPException(status_code=400, detail="Unsupported file type")

    filename_lower = filename.lower()
    for ext, file_type in SUPPORTED_EXTENSIONS.items():
        if filename_lower.endswith(ext):
            return file_type

    raise HTTPException(status_code=400, detail="Unsupported file type")


def get_mime_type(filename: str) -> str:
    """Get MIME type string for image files based on extension."""
    filename_lower = filename.lower()
    if filename_lower.endswith(".png"):
        return "image/png"
    elif filename_lower.endswith((".jpg", ".jpeg")):
        return "image/jpeg"
    elif filename_lower.endswith(".webp"):
        return "image/webp"
    elif filename_lower.endswith(".tiff"):
        return "image/tiff"
    elif filename_lower.endswith(".bmp"):
        return "image/bmp"
    return "image/png"


# ─── Endpoints ───────────────────────────────────────────────────────────────


@app.get("/")
async def root():
    """Health check / welcome endpoint."""
    return {
        "message": "AI Document Analysis API is running",
        "version": "1.0.0",
        "endpoints": {
            "analyze": "POST /analyze",
            "health": "GET /health",
        },
    }


@app.get("/health")
async def health():
    """Health status endpoint."""
    return {"status": "ok"}


@app.post("/analyze")
async def analyze_document(
    file: UploadFile = File(...),
    authorization: str | None = Header(default=None),
):
    """
    Analyze a document file (PDF, DOCX, or image).

    - Validates API key from Authorization header.
    - Detects file type from extension.
    - Extracts text using appropriate extractor.
    - Runs AI analysis (summary, entities, sentiment).
    - Returns structured JSON response.
    """
    start_time = time.time()

    # Step 1: Validate API key
    validate_api_key(authorization)

    logger.info(f"File received: {file.filename}")

    # Step 2: Validate file exists
    if not file or not file.filename:
        raise HTTPException(status_code=400, detail="File required")

    # Step 3: Detect file type from extension
    file_type = detect_file_type(file.filename)
    logger.info(f"Detected file type: {file_type}")

    # Step 4: Read file bytes
    try:
        file_bytes = await file.read()
    except Exception as e:
        logger.error(f"Failed to read file: {str(e)}")
        raise HTTPException(status_code=400, detail="Failed to read uploaded file")

    if not file_bytes:
        raise HTTPException(status_code=400, detail="File is empty")

    # Step 5: Extract text
    logger.info("Extracting text...")
    try:
        if file_type == "pdf":
            text = extract_text_from_pdf(file_bytes)
        elif file_type == "docx":
            text = extract_text_from_docx(file_bytes)
        elif file_type == "image":
            mime_type = get_mime_type(file.filename)
            text = extract_text_from_image(file_bytes, mime_type)
        else:
            raise HTTPException(status_code=400, detail="Unsupported file type")
    except HTTPException:
        raise
    except ValueError as e:
        logger.error(f"Text extraction failed: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Text extraction failed: {str(e)}")
    except Exception as e:
        logger.error(f"Text extraction error: {str(e)}")
        raise HTTPException(status_code=500, detail="Text extraction failed")

    # Step 6: Check if text was extracted
    if not text or not text.strip():
        elapsed = round(time.time() - start_time, 2)
        return JSONResponse(content={
            "success": False,
            "error": "No readable text found in the document",
            "processing_time": f"{elapsed}s",
        })

    logger.info(f"Text extracted: {len(text)} characters")

    # Step 7: AI Analysis
    logger.info("Running AI analysis...")
    try:
        analysis = analyze_text(text)
    except Exception as e:
        logger.error(f"AI analysis failed: {str(e)}")
        raise HTTPException(status_code=500, detail=f"AI analysis failed: {str(e)}")

    # Step 8: Build response
    elapsed = round(time.time() - start_time, 2)
    logger.info(f"Processing complete in {elapsed}s")

    return {
        "success": True,
        "summary": analysis["summary"],
        "entities": analysis["entities"],
        "sentiment": analysis["sentiment"],
        "processing_time": f"{elapsed}s",
    }


# ─── Error Handlers ──────────────────────────────────────────────────────────


@app.exception_handler(HTTPException)
async def http_exception_handler(request, exc):
    """Custom error handler to return clean JSON errors."""
    return JSONResponse(
        status_code=exc.status_code,
        content={"error": exc.detail},
    )


# ─── Run ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import uvicorn

    port = int(os.getenv("PORT", 8000))
    uvicorn.run("main:app", host="0.0.0.0", port=port, reload=True)
