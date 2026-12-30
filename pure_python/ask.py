"""Query: embed question -> retrieve -> build prompt -> generate."""
import argparse
from ollama_client import embed_texts, generate_answer
from vector_store import search
from config import TOP_K


def answer(question: str, top_k: int = TOP_K, show_context: bool = True) -> str:
    query_vector = embed_texts([question])[0]
    matches = search(query_vector, top_k)
    context_parts = []
    for number, match in enumerate(matches, start=1):
        context_parts.append(
            f'[{number}] Source: {match["metadata"]["source"]} '
            f'(chunk {match["metadata"]["chunk_index"]}, cosine distance {match["distance"]:.4f})\n'
            f'{match["text"]}'
        )
    context = "\n\n".join(context_parts)
    if show_context:
        print("\n=== RETRIEVED CONTEXT (before generation) ===")
        print(context)
    return generate_answer(question, context)


def main():
    parser = argparse.ArgumentParser(description="Ask the pure-Python Ollama RAG demo.")
    parser.add_argument("question", nargs="+", help="Question to ask")
    parser.add_argument("--top-k", type=int, default=TOP_K)
    args = parser.parse_args()
    question = " ".join(args.question)
    print("\n=== ANSWER ===")
    print(answer(question, args.top_k))


if __name__ == "__main__":
    main()
