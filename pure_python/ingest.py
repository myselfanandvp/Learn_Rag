"""Ingestion: load -> chunk -> embed -> persist."""
from .chunking import load_documents, build_chunks
from .ollama_client import embed_texts
from .vector_store import upsert_chunks
from .config import DATA_DIR

def main():
    chunks = build_chunks(load_documents(DATA_DIR))
    if not chunks:
        raise SystemExit(f"No .md or .txt documents found under {DATA_DIR}")
    print(f"Created {len(chunks)} chunks. Embedding with Ollama...")
    upsert_chunks(chunks, embed_texts([x["text"] for x in chunks]))
    print("Ingestion complete; vectors stored in Chroma.")

if __name__ == "__main__":
    main()
