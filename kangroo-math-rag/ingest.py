"""
Ingest Math Kangaroo sample PDFs from https://mathkangaroo.ca/samples (year-wise).
Downloads PDFs, chunks text, builds embeddings, and stores in Chroma vector DB.
"""
import io
import os
import re
import requests
from pathlib import Path

from pypdf import PdfReader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings

from config import (
    all_sample_urls,
    VECTOR_STORE_PATH,
    CHUNK_SIZE,
    CHUNK_OVERLAP,
    EMBEDDING_MODEL,
)


def download_pdf(url: str) -> bytes | None:
    """Download PDF from URL; return content or None on failure."""
    try:
        r = requests.get(url, timeout=30)
        r.raise_for_status()
        return r.content
    except Exception as e:
        print(f"  Skip {url}: {e}")
        return None


def pdf_to_text(content: bytes) -> str:
    """Extract text from PDF bytes."""
    reader = PdfReader(io.BytesIO(content))
    parts = []
    for page in reader.pages:
        parts.append(page.extract_text() or "")
    return "\n\n".join(parts)


def clean_text(text: str) -> str:
    """Light cleanup for question text."""
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def main():
    print("Using embedding model:", EMBEDDING_MODEL)
    embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)

    all_docs = []
    seen_urls = set()

    for year, grade_band, url in all_sample_urls():
        key = (year, grade_band)
        if url in seen_urls:
            continue
        seen_urls.add(url)
        print(f"Fetching {year} grade band {grade_band}...")
        raw = download_pdf(url)
        if not raw:
            continue
        text = pdf_to_text(raw)
        text = clean_text(text)
        if not text or len(text) < 50:
            print(f"  No usable text from {url}")
            continue

        # Chunk with metadata so RAG can filter by grade/year
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=CHUNK_SIZE,
            chunk_overlap=CHUNK_OVERLAP,
            separators=["\n\n", "\n", ". ", " ", ""],
        )
        chunks = splitter.split_text(text)
        for i, chunk in enumerate(chunks):
            all_docs.append({
                "page_content": chunk,
                "metadata": {
                    "year": year,
                    "grade_band": grade_band,
                    "source": url,
                    "chunk_index": i,
                },
            })
        print(f"  -> {len(chunks)} chunks")

    if not all_docs:
        print("No documents to index. Check URLs and network.")
        return

    # Build vector store
    Path(VECTOR_STORE_PATH).mkdir(parents=True, exist_ok=True)
    # Use LangChain Document type for Chroma
    from langchain_core.documents import Document
    documents = [Document(page_content=d["page_content"], metadata=d["metadata"]) for d in all_docs]

    vectorstore = Chroma.from_documents(
        documents=documents,
        embedding=embeddings,
        persist_directory=VECTOR_STORE_PATH,
        collection_name="math_kangaroo_samples",
    )
    vectorstore.persist()
    print(f"Saved vector store with {len(documents)} chunks to {VECTOR_STORE_PATH}")


if __name__ == "__main__":
    main()
