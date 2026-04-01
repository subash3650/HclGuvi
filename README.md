# AI-Powered Document Analysis & Extraction API

An intelligent document processing system that extracts, analyzes, and summarizes content from various document formats (PDF, DOCX, images with text) using AI.

## Features

- **Multi-format support**: PDF, DOCX, and image files (PNG, JPG, JPEG, TIFF, BMP, WebP)
- **Automatic text extraction** with layout preservation
- **OCR for images** using Tesseract with Gemini Vision fallback
- **AI-powered summarization** using Google Gemini
- **Key entity extraction**: names, organizations, dates, monetary amounts
- **Sentiment analysis**: Positive, Negative, or Neutral classification
- **Processing time tracking** for performance monitoring
- **API key authentication** via Bearer token

## Tech Stack

| Component       | Technology                     |
|----------------|-------------------------------|
| Backend        | Python 3.11 + FastAPI          |
| AI/ML          | Google Gemini 2.0 Flash        |
| OCR            | Tesseract OCR + Gemini Vision  |
| PDF Parsing    | PyMuPDF (fitz)                 |
| DOCX Parsing   | python-docx                    |
| Image Processing | Pillow                       |
| Deployment     | Docker + Render                |

## AI Tools Used

- **Google Gemini 2.0 Flash** — Used for text summarization, named entity extraction, and sentiment analysis via a single combined prompt for optimal performance.
- **Gemini Vision API** — Used as fallback OCR when Tesseract is unavailable, sending images directly to the model for text extraction.
- **Tesseract OCR** — Primary OCR engine for extracting text from images with Pillow-based preprocessing (grayscale conversion, contrast enhancement, sharpening).

## Setup

### Prerequisites

- Python 3.11+
- Tesseract OCR installed ([Installation Guide](https://github.com/tesseract-ocr/tesseract))
- Google Gemini API key

### Installation

```bash
# Clone the repository
git clone <your-repo-url>
cd AIDocAnalysis

# Create virtual environment
python -m venv venv
source venv/bin/activate  # Linux/Mac
venv\Scripts\activate     # Windows

# Install dependencies
pip install -r requirements.txt

# Set up environment variables
cp .env.example .env
# Edit .env with your API keys
```

### Running Locally

```bash
# Start the server
uvicorn main:app --reload --port 8000
```

The API will be available at `http://localhost:8000`

Swagger docs: `http://localhost:8000/docs`

## API Usage

### Authentication

All requests to `/analyze` require a Bearer token in the Authorization header.

### Endpoints

#### `GET /` — Health check

```bash
curl http://localhost:8000/
```

#### `GET /health` — Status

```bash
curl http://localhost:8000/health
```

#### `POST /analyze` — Analyze a document

```bash
curl -X POST \
  -H "Authorization: Bearer your_api_key" \
  -F "file=@document.pdf" \
  http://localhost:8000/analyze
```

### Response Format

```json
{
  "success": true,
  "summary": "A concise summary of the document content.",
  "entities": {
    "names": ["John Doe", "Jane Smith"],
    "organizations": ["ABC Corp", "XYZ Inc"],
    "dates": ["12 Jan 2024", "March 2023"],
    "amounts": ["$5,000", "€1,200"]
  },
  "sentiment": "Positive",
  "processing_time": "2.3s"
}
```

### Error Responses

| Status | Body | Reason |
|--------|------|--------|
| 401 | `{"error": "Unauthorized"}` | Missing or invalid API key |
| 400 | `{"error": "File required"}` | No file uploaded |
| 400 | `{"error": "Unsupported file type"}` | File is not PDF/DOCX/image |

## Project Structure

```
AIDocAnalysis/
├── main.py                     # FastAPI app with /analyze endpoint
├── extractors/
│   ├── __init__.py
│   ├── pdf_extractor.py        # PDF text extraction (PyMuPDF)
│   ├── docx_extractor.py       # DOCX text extraction (python-docx)
│   └── image_extractor.py      # Image OCR (Tesseract + Gemini Vision)
├── analyzers/
│   ├── __init__.py
│   └── ai_analyzer.py          # Gemini AI analysis (single prompt)
├── requirements.txt
├── Dockerfile
├── render.yaml
├── .env.example
└── README.md
```

## Deployment

### Docker

```bash
docker build -t ai-doc-analysis .
docker run -p 8000:8000 --env-file .env ai-doc-analysis
```

### Render

1. Push code to GitHub
2. Connect repository on Render
3. Set environment variables (`GEMINI_API_KEY`, `API_KEY`)
4. Deploy as Docker web service

## Limitations

- Text extraction quality depends on document formatting and image clarity
- OCR may be less accurate for handwritten text or low-resolution images
- Large documents are truncated to 15,000 characters for AI processing
- Processing time depends on document size and AI model response time
- Tesseract OCR must be installed on the system for primary OCR (Gemini Vision is used as fallback)
