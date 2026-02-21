"""
Configuration for Math Kangaroo sample papers RAG.
Base URL: https://mathkangaroo.ca/samples/en (year-wise pages)
PDFs: https://docs.mathkangaroo.ca/samples/{year}/{year}gr{grade}e.pdf
"""
import os

# Years to ingest (expand as needed)
SAMPLE_YEARS = [2018, 2019, 2020, 2021, 2022, 2023]

# Grade bands: 0102 = grades 1-2, 0304 = 3-4, etc.
GRADE_BANDS = ["0102", "0304", "0506", "0708", "0910", "1112"]

def sample_pdf_url(year: int, grade_band: str) -> str:
    """Build PDF URL for a given year and grade band."""
    return f"https://docs.mathkangaroo.ca/samples/{year}/{year}gr{grade_band}e.pdf"

def all_sample_urls():
    """Yield (year, grade_band, url) for all configured samples."""
    for year in SAMPLE_YEARS:
        for band in GRADE_BANDS:
            yield year, band, sample_pdf_url(year, band)

# Vector store path (local Chroma)
VECTOR_STORE_PATH = os.path.join(os.path.dirname(__file__), "chroma_mathkangaroo")

# Chunking for RAG
CHUNK_SIZE = 800
CHUNK_OVERLAP = 150

# HuggingFace free LLM (no API key required with inference API or use local)
# Alternatives: "mistralai/Mistral-7B-Instruct-v0.2", "HuggingFaceH4/zephyr-7b-beta"
HF_LLM_MODEL = "HuggingFaceH4/zephyr-7b-beta"
# Embedding model (runs locally, free)
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
