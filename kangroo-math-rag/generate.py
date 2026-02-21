"""
RAG-based question paper generator.
Retrieves relevant sample questions from the vector DB and uses an LLM to generate
new questions in Math Kangaroo style.
"""
import os
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough

from config import VECTOR_STORE_PATH, EMBEDDING_MODEL

# Prefer HuggingFace Hub API (free tier) if token set; else local pipeline
USE_HF_HUB = bool(os.environ.get("HUGGINGFACEHUB_API_TOKEN"))


def get_llm():
    """Return a free LLM: HuggingFace Hub (if token set) or local pipeline."""
    if USE_HF_HUB:
        from langchain_community.llms import HuggingFaceHub
        return HuggingFaceHub(
            repo_id=os.environ.get("HF_LLM_MODEL", "HuggingFaceH4/zephyr-7b-beta"),
            model_kwargs={"max_new_tokens": 1024, "temperature": 0.7},
        )
    from langchain_community.llms import HuggingFacePipeline
    from transformers import pipeline
    # Small model that runs on CPU
    pipe = pipeline(
        "text2text-generation",
        model="google/flan-t5-small",
        max_length=512,
    )
    return HuggingFacePipeline(pipeline=pipe)


def get_vector_store():
    """Load existing Chroma store."""
    embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)
    return Chroma(
        persist_directory=VECTOR_STORE_PATH,
        embedding_function=embeddings,
        collection_name="math_kangaroo_samples",
    )


def format_docs(docs):
    return "\n\n---\n\n".join(d.page_content for d in docs)


def main():
    if not os.path.isdir(VECTOR_STORE_PATH):
        print("Run ingest.py first to build the vector database.")
        return

    vectorstore = get_vector_store()
    retriever = vectorstore.as_retriever(search_kwargs={"k": 8})

    prompt = PromptTemplate.from_template("""You are an expert at creating math contest questions in the style of the Math Kangaroo contest.
Use the following sample questions and format from past papers ONLY as style and format reference.
Generate NEW questions that match the style, difficulty progression (3-, 4-, 5-point questions), and topic mix.
Output clear question text with multiple choice options (A, B, C, D or E where applicable) and indicate correct answer.
Keep each question self-contained.

SAMPLE QUESTIONS FROM PAST PAPERS:
{context}

USER REQUEST: {question}

Generate the requested questions in the same style as the samples above. Number each question and give full multiple-choice options.""")

    llm = get_llm()
    chain = (
        {"context": retriever | format_docs, "question": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )

    print("RAG Question Paper Generator (Math Kangaroo style)")
    print("Example: 'Generate 5 grade 3-4 level geometry and pattern questions'")
    print("Type 'quit' to exit.\n")
    while True:
        try:
            user_input = input("Your request: ").strip()
        except EOFError:
            break
        if not user_input or user_input.lower() in ("quit", "exit", "q"):
            break
        print("\nGenerating...\n")
        result = chain.invoke(user_input)
        print(result)
        print("\n" + "-" * 60 + "\n")


if __name__ == "__main__":
    main()
