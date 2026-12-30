"""Ingestion: load -> chunk -> embed -> persist."""
from chunking import load_documents, build_chunks
from ollama_client import embed_texts
from vector_store import upsert_chunks
from config import DATA_DIR


def main():
    documents = load_documents(DATA_DIR)
    chunks = build_chunks(documents)
    if not chunks:
        raise SystemExit(f"No .md or .txt documents found under {DATA_DIR}")
    print(f"Loaded {len(documents)} documents; created {len(chunks)} chunks.")
    vectors = embed_texts([item["text"] for item in chunks])
    upsert_chunks(chunks, vectors)
    print(f"Stored {len(chunks)} vectors in Chroma.")


if __name__ == "__main__":
    main()
