"""Query: embed question -> retrieve -> build prompt -> generate."""
import argparse
from .ollama_client import embed_texts, generate_answer
from .vector_store import search
from .config import TOP_K

def answer(question: str, top_k: int = TOP_K) -> str:
    matches = search(embed_texts([question])[0], top_k)
    context = "\\n\\n".join(
        f'[{i}] Source: {m["metadata"]["source"]} (chunk {m["metadata"]["chunk_index"]}, cosine distance {m["distance"]:.4f})\\n{m["text"]}'
        for i, m in enumerate(matches, 1)
    )
    print("\\n=== RETRIEVED CONTEXT (before generation) ===\\n" + context)
    return generate_answer(question, context)

def main():
    parser = argparse.ArgumentParser(description="Ask the pure-Python Ollama RAG demo.")
    parser.add_argument("question", nargs="+")
    parser.add_argument("--top-k", type=int, default=TOP_K)
    args = parser.parse_args()
    print("\\n=== ANSWER ===")
    print(answer(" ".join(args.question), args.top_k))

if __name__ == "__main__":
    main()
