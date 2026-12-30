"""LangChain ingestion pipeline: load -> split -> embed -> Chroma."""
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaEmbeddings
from langchain_chroma import Chroma
from .config import DATA_DIR, DB_DIR, COLLECTION_NAME, OLLAMA_URL, EMBED_MODEL, CHUNK_SIZE, CHUNK_OVERLAP

def main():
    docs = []
    for path in sorted(DATA_DIR.rglob("*")):
        if path.is_file() and path.suffix.lower() in {".md", ".txt"}:
            content = path.read_text(encoding="utf-8").strip()
            if content:
                docs.append(Document(page_content=content, metadata={"source": str(path.relative_to(DATA_DIR.parent))}))
    splitter = RecursiveCharacterTextSplitter(chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP, add_start_index=True)
    chunks = splitter.split_documents(docs)
    if not chunks:
        raise SystemExit(f"No .md or .txt documents found under {DATA_DIR}")
    embeddings = OllamaEmbeddings(model=EMBED_MODEL, base_url=OLLAMA_URL)
    Chroma.from_documents(documents=chunks, embedding=embeddings, persist_directory=str(DB_DIR), collection_name=COLLECTION_NAME)
    print(f"Loaded {len(docs)} documents, split into {len(chunks)} chunks, and stored them in Chroma.")

if __name__ == "__main__":
    main()
