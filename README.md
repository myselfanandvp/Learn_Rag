# Learn RAG with Ollama

A hands-on Retrieval-Augmented Generation (RAG) learning project with two implementations: a framework-free Python workflow and an equivalent LangChain workflow. Both use your local Ollama models and a persistent Chroma vector database. **uv** manages Python dependencies and the virtual environment.

## Your local models

- Chat / generation: `qwen3.5:4b`
- Embeddings: `qwen3-embedding:0.6b`

The embedding model converts documents and questions into vectors. The chat model generates the answer using retrieved context. They have different responsibilities and are not interchangeable. Use the same embedding model for document and query embeddings.

## Project layout

```text
Learn_Rag/
├── data/                 # Shared demo knowledge base
│   └── anand_profile.md  # Professional profile details supplied for this demo
├── pure_python/          # Explicit RAG pipeline; no LangChain
├── langchain_rag/        # Equivalent pipeline using LangChain
├── pyproject.toml        # uv project and dependency configuration
├── .python-version       # Python version selected by uv
├── uv.lock               # Generated and maintained by uv
├── .chroma/              # Created locally at runtime; ignored by Git
└── README.md
```

## Requirements

- Python 3.11 or newer
- [uv](https://docs.astral.sh/uv/) installed
- Ollama running locally at `http://localhost:11434`
- `qwen3-embedding:0.6b` and `qwen3.5:4b`

Install uv using the official installer if it is not already installed:

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

Start Ollama and verify the models:

```bash
ollama serve
ollama list
```

If necessary:

```bash
ollama pull qwen3-embedding:0.6b
ollama pull qwen3.5:4b
```

## Quick start: pure Python

Run these commands from the repository root:

```bash
uv sync
uv run python -m pure_python.ingest
uv run python -m pure_python.ask "What backend technologies does Anand use?"
```

`uv sync` creates the project virtual environment (normally `.venv/`), resolves and installs the default dependencies from `pyproject.toml`, and maintains `uv.lock`.

## Quick start: LangChain

Install the optional LangChain dependency group:

```bash
uv sync --extra langchain
uv run python -m langchain_rag.ingest
uv run python -m langchain_rag.ask "What backend technologies does Anand use?"
```

The optional group includes the LangChain integrations, Chroma integration, Ollama integration, and text splitter. It also installs the base dependencies.

## Useful uv commands

| Command | Purpose |
|---|---|
| `uv sync` | Install the default pure-Python dependencies from the lockfile |
| `uv sync --extra langchain` | Install base dependencies plus LangChain |
| `uv run python -m pure_python.ingest` | Run pure-Python ingestion in the project environment |
| `uv run python -m pure_python.ask "question"` | Ask the pure-Python RAG system |
| `uv run python -m langchain_rag.ingest` | Run LangChain ingestion |
| `uv run python -m langchain_rag.ask "question"` | Ask the LangChain RAG system |
| `uv lock` | Re-resolve and update the lockfile |
| `uv sync --locked` | Install exactly from the lockfile and fail if it needs updating |
| `uv add package-name` | Add a runtime dependency to the project |
| `uv add --optional langchain package-name` | Add a dependency to the optional LangChain group |

## How to learn with this repository

1. Read the source data in `data/anand_profile.md`.
2. Run ingestion and understand how files become chunks, embeddings, and vector records.
3. Ask a question and inspect the retrieved chunks printed before the answer.
4. Change chunk size, overlap, and top-k to observe how retrieval changes.
5. Compare the explicit functions in `pure_python/` with the abstractions in `langchain_rag/`.
6. Ask a question whose answer is absent from the data and check whether the model abstains.

## Why Chroma?

Chroma is a practical local-first vector database for this demo. It persists data on disk, supports similarity search, and is straightforward to inspect from Python. The two implementations use separate local persistence directories and collections.

## Privacy and scope

The sample corpus contains professional details shared for this demo, not private contact information. Review the data file before making the repository public or adding more personal details. Never add passwords, API keys, tokens, or other secrets.

The project is for learning, not production. It does not include authentication, a web UI, reranking, document access controls, or a full document-update lifecycle. The pure-Python implementation is framework-free at the RAG orchestration level; it still uses infrastructure libraries (Chroma and requests), rather than implementing a vector database or HTTP client from scratch.

## More detailed guides

- [Pure Python RAG walkthrough](pure_python/README.md)
- [LangChain RAG walkthrough](langchain_rag/README.md)
- [Demo knowledge base](data/README.md)
