# Learn RAG with Ollama

A hands-on Retrieval-Augmented Generation (RAG) learning project with two implementations: a framework-free Python workflow and an equivalent LangChain workflow. Both use your local Ollama models and a persistent Chroma vector database.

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
├── .chroma/              # Created locally at runtime; ignored by Git
└── README.md
```

## Requirements

- Python 3.11 or newer
- Ollama running locally at `http://localhost:11434`
- `qwen3-embedding:0.6b` and `qwen3.5:4b`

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
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r pure_python/requirements.txt
python -m pure_python.ingest
python -m pure_python.ask "What backend technologies does Anand use?"
```

## Quick start: LangChain

Use the same virtual environment and install the second dependency set:

```bash
pip install -r langchain_rag/requirements.txt
python -m langchain_rag.ingest
python -m langchain_rag.ask "What backend technologies does Anand use?"
```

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
