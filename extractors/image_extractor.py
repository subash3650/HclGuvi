"""
Image Text Extractor
Uses pytesseract for OCR with Pillow preprocessing.
Falls back to Gemini Vision if Tesseract is unavailable.
"""

import io
import os
import logging
from PIL import Image, ImageEnhance, ImageFilter

logger = logging.getLogger(__name__)

# Check if Tesseract is available
TESSERACT_AVAILABLE = False
try:
    import pytesseract
    # Try to get tesseract version to confirm it's installed
    pytesseract.get_tesseract_version()
    TESSERACT_AVAILABLE = True
    logger.info("Tesseract OCR is available")
except Exception:
    logger.warning("Tesseract OCR not available, will use Gemini Vision fallback")


def _preprocess_image(image: Image.Image) -> Image.Image:
    """
    Preprocess image for better OCR results.
    Converts to grayscale, enhances contrast, and sharpens.
    """
    # Convert to grayscale
    image = image.convert("L")

    # Enhance contrast
    enhancer = ImageEnhance.Contrast(image)
    image = enhancer.enhance(2.0)

    # Sharpen
    image = image.filter(ImageFilter.SHARPEN)

    return image


def extract_text_from_image_tesseract(file_bytes: bytes) -> str:
    """
    Extract text from an image using Tesseract OCR.

    Args:
        file_bytes: Raw bytes of the image file.

    Returns:
        Extracted text as a string.
    """
    try:
        image = Image.open(io.BytesIO(file_bytes))
        processed = _preprocess_image(image)

        text = pytesseract.image_to_string(processed)
        logger.info(f"Tesseract OCR complete: {len(text)} characters extracted")
        return text

    except Exception as e:
        logger.error(f"Tesseract OCR failed: {str(e)}")
        raise ValueError(f"Failed to extract text from image via Tesseract: {str(e)}")


def extract_text_from_image_gemini(file_bytes: bytes, mime_type: str = "image/png") -> str:
    """
    Extract text from an image using Gemini Vision API (fallback).

    Args:
        file_bytes: Raw bytes of the image file.
        mime_type: MIME type of the image.

    Returns:
        Extracted text as a string.
    """
    try:
        import google.generativeai as genai

        api_key = os.getenv("GEMINI_API_KEY")
        if not api_key:
            raise ValueError("GEMINI_API_KEY not set for Vision fallback")

        genai.configure(api_key=api_key)
        model = genai.GenerativeModel("gemini-2.0-flash")

        image = Image.open(io.BytesIO(file_bytes))

        response = model.generate_content(
            [
                "Extract ALL text from this image. Return ONLY the extracted text, preserving the original layout and formatting as much as possible. Do not add any commentary.",
                image,
            ]
        )

        text = response.text
        logger.info(f"Gemini Vision OCR complete: {len(text)} characters extracted")
        return text

    except Exception as e:
        logger.error(f"Gemini Vision OCR failed: {str(e)}")
        raise ValueError(f"Failed to extract text from image via Gemini Vision: {str(e)}")


def extract_text_from_image(file_bytes: bytes, mime_type: str = "image/png") -> str:
    """
    Extract text from an image. Uses Tesseract if available, otherwise Gemini Vision.

    Args:
        file_bytes: Raw bytes of the image file.
        mime_type: MIME type of the image.

    Returns:
        Extracted text as a string.
    """
    if TESSERACT_AVAILABLE:
        try:
            text = extract_text_from_image_tesseract(file_bytes)
            if text.strip():
                return text
            # If Tesseract returns empty, try Gemini Vision
            logger.warning("Tesseract returned empty text, falling back to Gemini Vision")
        except Exception:
            logger.warning("Tesseract failed, falling back to Gemini Vision")

    return extract_text_from_image_gemini(file_bytes, mime_type)
