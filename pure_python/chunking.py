"""A readable character-based chunker; no text-splitting framework."""
from pathlib import Path
from config import CHUNK_SIZE, CHUNK_OVERLAP


def load_documents(data_dir: Path) -> list[dict]:
    documents = []
    for path in sorted(data_dir.rglob("*")):
        if path.is_file() and path.suffix.lower() in {".md", ".txt"}:
            text = path.read_text(encoding="utf-8").strip()
            if text:
                documents.append({"source": str(path.relative_to(data_dir.parent)), "text": text})
    return documents


def split_text(text: str, chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[str]:
    """Split text into overlapping windows, preferring a nearby whitespace boundary."""
    if chunk_size <= 0 or overlap < 0 or overlap >= chunk_size:
        raise ValueError("Require chunk_size > 0 and 0 <= overlap < chunk_size.")
    chunks, start = [], 0
    while start < len(text):
        end = min(start + chunk_size, len(text))
        if end < len(text):
            boundary = text.rfind("\n", start + chunk_size // 2, end)
            if boundary == -1:
                boundary = text.rfind(" ", start + chunk_size // 2, end)
            if boundary > start:
                end = boundary
        piece = text[start:end].strip()
        if piece:
            chunks.append(piece)
        if end >= len(text):
            break
        start = max(end - overlap, start + 1)
    return chunks


def build_chunks(documents: list[dict]) -> list[dict]:
    result = []
    for document in documents:
        for index, chunk in enumerate(split_text(document["text"])):
            result.append({
                "id": f'{document["source"]}::chunk-{index:04d}',
                "source": document["source"],
                "chunk_index": index,
                "text": chunk,
            })
    return result
