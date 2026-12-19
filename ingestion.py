import time

from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_google_genai._common import GoogleGenerativeAIError
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_unstructured import UnstructuredLoader

load_dotenv()

urls = [
    "https://lilianweng.github.io/posts/2023-06-23-agent/",
    "https://lilianweng.github.io/posts/2023-03-15-prompt-engineering/",
    "https://lilianweng.github.io/posts/2023-10-25-adv-attack-llm/",
]

embeddings = GoogleGenerativeAIEmbeddings(model="gemini-embedding-2-preview")

vectorstore = Chroma(
    collection_name="rag-chroma",
    embedding_function=embeddings,
    persist_directory="./.chroma",
)

retriever = vectorstore.as_retriever()


def _add_batch_with_retry(batch, ids, max_retries=5):
    for attempt in range(1, max_retries + 1):
        try:
            vectorstore.add_documents(batch, ids=ids)
            return
        except GoogleGenerativeAIError as e:
            if "429" not in str(e) and "RESOURCE_EXHAUSTED" not in str(e):
                raise
            if attempt == max_retries:
                raise
            wait = 65
            print(
                f"Rate limited (429), retrying in {wait}s "
                f"({attempt}/{max_retries})..."
            )
            time.sleep(wait)


def ingest(batch_size=80, sleep_seconds=65):
    docs = [
        UnstructuredLoader(
            web_url=url, chunking_strategy="basic", max_characters=1000000
        ).load()
        for url in urls
    ]
    docs_list = [item for sublist in docs for item in sublist]

    text_splitter = RecursiveCharacterTextSplitter.from_tiktoken_encoder(
        chunk_size=250, chunk_overlap=0
    )
    doc_splits = text_splitter.split_documents(docs_list)

    existing_ids = set(vectorstore._collection.get(include=[])["ids"])
    pending = [
        (f"doc-{i}", doc)
        for i, doc in enumerate(doc_splits)
        if f"doc-{i}" not in existing_ids
    ]

    if not pending:
        print(f"All {len(doc_splits)} chunks already indexed in ./.chroma.")
        return

    print(
        f"Indexing {len(pending)}/{len(doc_splits)} chunks "
        f"in batches of {batch_size}..."
    )
    total_batches = (len(pending) + batch_size - 1) // batch_size
    for batch_num, i in enumerate(range(0, len(pending), batch_size), start=1):
        chunk = pending[i : i + batch_size]
        ids = [doc_id for doc_id, _ in chunk]
        batch = [doc for _, doc in chunk]
        print(f"Batch {batch_num}/{total_batches} ({len(batch)} docs)...")
        _add_batch_with_retry(batch, ids)
        if i + batch_size < len(pending):
            print(f"Sleeping {sleep_seconds}s for free-tier rate limit...")
            time.sleep(sleep_seconds)

    print("Ingestion complete.")


if __name__ == "__main__":
    ingest()