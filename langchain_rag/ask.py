"""LangChain retrieval and generation pipeline."""
import argparse
from langchain_ollama import OllamaEmbeddings, ChatOllama
from langchain_chroma import Chroma
from .config import DB_DIR, COLLECTION_NAME, OLLAMA_URL, EMBED_MODEL, CHAT_MODEL, TOP_K

def answer(question: str, top_k: int = TOP_K) -> str:
    embeddings = OllamaEmbeddings(model=EMBED_MODEL, base_url=OLLAMA_URL)
    store = Chroma(collection_name=COLLECTION_NAME, persist_directory=str(DB_DIR), embedding_function=embeddings)
    matches = store.similarity_search_with_score(question, k=top_k)
    if not matches:
        raise RuntimeError("No chunks retrieved. Run ingestion first.")
    context = "\\n\\n".join(
        f'[{i}] Source: {doc.metadata.get("source", "unknown")} (distance {distance:.4f})\\n{doc.page_content}'
        for i, (doc, distance) in enumerate(matches, 1)
    )
    print("\\n=== RETRIEVED CONTEXT (before generation) ===\\n" + context)
    prompt = ("Answer only from the retrieved context. If the answer is absent, say you do not know based on the available documents. "
              "Do not invent facts. Cite source labels such as [1].\\n\\n"
              f"Retrieved context:\\n{context}\\n\\nQuestion: {question}")
    model = ChatOllama(model=CHAT_MODEL, base_url=OLLAMA_URL, temperature=0.2)
    return model.invoke(prompt).content

def main():
    parser = argparse.ArgumentParser(description="Ask the LangChain Ollama RAG demo.")
    parser.add_argument("question", nargs="+")
    parser.add_argument("--top-k", type=int, default=TOP_K)
    args = parser.parse_args()
    print("\\n=== ANSWER ===")
    print(answer(" ".join(args.question), args.top_k))

if __name__ == "__main__":
    main()
