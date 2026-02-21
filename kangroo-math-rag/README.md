# Math Kangaroo RAG – Question Paper Generator

This project is a **valid RAG (Retrieval-Augmented Generation)** use case: it retrieves sample Math Kangaroo contest papers from [mathkangaroo.ca/samples](https://mathkangaroo.ca/samples/en) (year-wise), builds a vector database of question-style content, and uses a free LLM to generate new question papers in the same style.

## Why RAG Fits This Use Case

| Step | Role |
|------|------|
| **Retrieval** | Fetch relevant sample questions by grade, topic, and difficulty from the vector store. |
| **Augmentation** | Provide those samples as context (style, format, scoring, wording) to the LLM. |
| **Generation** | LLM produces **new** questions that match Math Kangaroo style and structure. |

So the RAG does not just “answer questions about” the samples; it uses them as **style/template context** to generate new, similar questions—which is a standard and valid RAG pattern.

## Data Source

- **Base URL**: https://mathkangaroo.ca/samples/en (year-wise index).
- **PDFs**: `https://docs.mathkangaroo.ca/samples/{year}/{year}gr{grade}e.pdf`  
  Example: [2018 Grade 1–2 (English)](https://docs.mathkangaroo.ca/samples/2018/2018gr0102e.pdf).
- **Grade bands**: 0102, 0304, 0506, 0708, 0910, 1112 (e.g. 0102 = grades 1–2).

## Setup

```bash
cd math-kangaroo-rag
python -m venv .venv
.venv\Scripts\activate   # Windows
# source .venv/bin/activate  # Linux/macOS
pip install -r requirements.txt
```

### Optional: Better quality with Hugging Face Hub (free tier)

For stronger generation, use a Hub model instead of the default local one:

1. Create a token at [huggingface.co/settings/tokens](https://huggingface.co/settings/tokens).
2. Set:
   ```bash
   set HUGGINGFACEHUB_API_TOKEN=your_token_here
   ```
   The app will then use the Hub LLM (e.g. Zephyr) instead of the local pipeline.

## Usage

### 1. Ingest sample papers (build vector DB)

Downloads PDFs from the configured years and grade bands, chunks them, embeds with HuggingFace (e.g. `all-MiniLM-L6-v2`), and stores in Chroma:

```bash
python ingest.py
```

Edit `config.py` to change `SAMPLE_YEARS` or `GRADE_BANDS` if you want different years or grades.

### 2. Generate question papers (RAG + LLM)

Loads the vector store, retrieves relevant chunks for your query, and asks the LLM to generate new questions in Math Kangaroo style:

```bash
python generate.py
```

Example prompts:

- *“Generate 5 grade 3–4 level geometry and pattern questions.”*
- *“Create 6 number theory and logic questions in 3-, 4-, and 5-point style.”*
- *“Give me 10 questions similar to the 2022 samples for grades 5–6.”*

## Project Layout

```
math-kangaroo-rag/
├── config.py      # URLs, years, grade bands, chunk size, model names
├── ingest.py      # Download PDFs → chunk → embed → Chroma
├── generate.py    # RAG: retriever + prompt + free LLM
├── requirements.txt
└── README.md
```

After ingestion, a `chroma_mathkangaroo/` directory holds the vector DB.

## Tech Stack

- **LangChain** – RAG chain, retriever, prompts.
- **Chroma** – vector store.
- **HuggingFace** – embeddings (`sentence-transformers/all-MiniLM-L6-v2`) and optional Hub LLM.
- **Free LLM** – local `google/flan-t5-small` by default, or HuggingFace Hub (e.g. Zephyr) if `HUGGINGFACEHUB_API_TOKEN` is set.
- **Sample source** – Math Kangaroo PDFs from https://mathkangaroo.ca/samples (year-wise).

## Summary

Yes, **using RAG to generate sample question papers from Math Kangaroo samples and an LLM query is a valid use case**: retrieval finds the right style and format examples, and the LLM uses that context to produce new, consistent contest-style questions.
