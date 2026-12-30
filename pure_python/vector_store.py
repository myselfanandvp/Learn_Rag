"""Chroma persistence with explicit embeddings (no LangChain abstraction)."""
import chromadb
from config import DB_DIR, COLLECTION_NAME


def get_collection():
    client = chromadb.PersistentClient(path=str(DB_DIR))
    return client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )


def upsert_chunks(chunks: list[dict], embeddings: list[list[float]]) -> None:
    if len(chunks) != len(embeddings):
        raise ValueError("Each chunk must have exactly one embedding.")
    collection = get_collection()
    # Upsert makes rerunning ingestion safe: stable IDs update existing records.
    collection.upsert(
        ids=[item["id"] for item in chunks],
        documents=[item["text"] for item in chunks],
        embeddings=embeddings,
        metadatas=[{"source": item["source"], "chunk_index": item["chunk_index"]} for item in chunks],
    )


def search(query_embedding: list[float], top_k: int = 4) -> list[dict]:
    collection = get_collection()
    if collection.count() == 0:
        raise RuntimeError("The vector collection is empty. Run ingestion first.")
    result = collection.query(query_embeddings=[query_embedding], n_results=min(top_k, collection.count()))
    matches = []
    for i, text in enumerate(result["documents"][0]):
        matches.append({
            "text": text,
            "metadata": result["metadatas"][0][i],
            "distance": result["distances"][0][i],
        })
    return matches
