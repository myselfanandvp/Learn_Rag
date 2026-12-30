"""Small, explicit HTTP client for Ollama's local API."""
import requests
from config import OLLAMA_URL, EMBED_MODEL, CHAT_MODEL


class OllamaError(RuntimeError):
    pass


def embed_texts(texts: list[str]) -> list[list[float]]:
    """Embed a batch of strings using Ollama's /api/embed endpoint."""
    if not texts:
        return []
    try:
        response = requests.post(
            f"{OLLAMA_URL}/api/embed",
            json={"model": EMBED_MODEL, "input": texts, "truncate": True},
            timeout=180,
        )
        response.raise_for_status()
        vectors = response.json().get("embeddings")
        if not vectors or len(vectors) != len(texts):
            raise OllamaError("Ollama returned an unexpected embeddings response.")
        return vectors
    except requests.RequestException as exc:
        raise OllamaError(f"Could not reach Ollama at {OLLAMA_URL}: {exc}") from exc


def generate_answer(question: str, context: str) -> str:
    """Ask the chat model to answer strictly from retrieved context."""
    system = (
        "You are a careful RAG demonstration assistant. Answer only from the supplied "
        "retrieved context. If the context does not contain the answer, say you do not "
        "know based on the available documents. Do not invent facts. Cite source labels "
        "like [1] when making claims."
    )
    user = f"Retrieved context:\n{context}\n\nQuestion: {question}"
    try:
        response = requests.post(
            f"{OLLAMA_URL}/api/chat",
            json={
                "model": CHAT_MODEL,
                "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
                "stream": False,
                "options": {"temperature": 0.2},
            },
            timeout=300,
        )
        response.raise_for_status()
        return response.json()["message"]["content"].strip()
    except (requests.RequestException, KeyError, TypeError) as exc:
        raise OllamaError(f"Ollama generation failed: {exc}") from exc
