"""
AI Analyzer Module
Uses Google Gemini to generate summary, extract entities, and analyze sentiment
from document text — all in a single API call for speed.
"""

import os
import json
import re
import logging
import google.generativeai as genai

logger = logging.getLogger(__name__)

# Maximum characters to send to AI (avoids huge input / slow response)
MAX_TEXT_LENGTH = 15000


def _clean_json_response(response_text: str) -> dict:
    """
    Clean and parse JSON from Gemini response.
    Handles cases where Gemini wraps JSON in markdown code blocks
    or includes extra text.
    """
    # Remove markdown code block wrappers
    cleaned = re.sub(r"```json\s*", "", response_text)
    cleaned = re.sub(r"```\s*", "", cleaned)
    cleaned = cleaned.strip()

    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        # Try to find JSON object in the response
        match = re.search(r"\{[\s\S]*\}", cleaned)
        if match:
            try:
                return json.loads(match.group())
            except json.JSONDecodeError:
                pass

    logger.error(f"Failed to parse JSON from response: {response_text[:200]}")
    raise ValueError("Failed to parse AI response as JSON")


def _normalize_sentiment(sentiment: str) -> str:
    """
    Normalize sentiment to exactly one of: Positive, Negative, Neutral.
    """
    if not isinstance(sentiment, str):
        return "Neutral"

    sentiment = sentiment.strip().capitalize()

    if sentiment in ["Positive", "Negative", "Neutral"]:
        return sentiment

    # Handle common variations
    lower = sentiment.lower()
    if "positive" in lower:
        return "Positive"
    elif "negative" in lower:
        return "Negative"
    else:
        return "Neutral"


def _deduplicate_list(items: list) -> list:
    """
    Remove duplicates from a list while preserving order.
    """
    if not isinstance(items, list):
        return []
    seen = set()
    result = []
    for item in items:
        item_str = str(item).strip()
        if item_str and item_str.lower() not in seen:
            seen.add(item_str.lower())
            result.append(item_str)
    return result


def analyze_text(text: str) -> dict:
    """
    Analyze text using Gemini AI to extract summary, entities, and sentiment.

    Args:
        text: The document text to analyze.

    Returns:
        Dictionary with summary, entities, and sentiment.
    """
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise ValueError("GEMINI_API_KEY environment variable is not set")

    genai.configure(api_key=api_key)
    model = genai.GenerativeModel("gemini-2.0-flash")

    # Truncate text to avoid huge inputs and slow responses
    truncated_text = text[:MAX_TEXT_LENGTH]
    if len(text) > MAX_TEXT_LENGTH:
        logger.warning(
            f"Text truncated from {len(text)} to {MAX_TEXT_LENGTH} characters"
        )

    prompt = f"""Analyze the following text and return a JSON object with exactly these fields:

1. "summary": A concise and accurate summary of the content (3-5 sentences).
2. "entities": An object with these keys:
   - "names": list of person names mentioned
   - "organizations": list of organization/company names mentioned
   - "dates": list of dates mentioned
   - "amounts": list of monetary amounts mentioned
3. "sentiment": The overall sentiment of the content — must be exactly one of: "Positive", "Negative", or "Neutral"

Rules:
- Return ONLY valid JSON, no markdown formatting, no extra text.
- If no entities of a type are found, return an empty list for that type.
- Be thorough in extracting ALL entities from the text.
- The summary should capture the main points accurately.

Text to analyze:
\"\"\"
{truncated_text}
\"\"\"
"""

    try:
        logger.info("Sending text to Gemini for analysis...")
        response = model.generate_content(prompt)
        raw_response = response.text

        logger.info(f"Gemini response received ({len(raw_response)} chars)")

        # Parse and clean the response
        result = _clean_json_response(raw_response)

        # Normalize and validate the response structure
        summary = result.get("summary", "No summary available.")
        if not isinstance(summary, str) or not summary.strip():
            summary = "No summary available."

        entities = result.get("entities", {})
        if not isinstance(entities, dict):
            entities = {}

        normalized_entities = {
            "names": _deduplicate_list(entities.get("names", [])),
            "organizations": _deduplicate_list(entities.get("organizations", [])),
            "dates": _deduplicate_list(entities.get("dates", [])),
            "amounts": _deduplicate_list(entities.get("amounts", [])),
        }

        sentiment = _normalize_sentiment(result.get("sentiment", "Neutral"))

        return {
            "summary": summary,
            "entities": normalized_entities,
            "sentiment": sentiment,
        }

    except ValueError:
        # Re-raise JSON parsing errors
        raise
    except Exception as e:
        logger.error(f"AI analysis failed: {str(e)}")
        raise ValueError(f"AI analysis failed: {str(e)}")
