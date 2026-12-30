# Learn RAG with Ollama

A hands-on Retrieval-Augmented Generation (RAG) learning project with two implementations: a framework-free Python workflow and an equivalent LangChain workflow. Both use your local Ollama models and a persistent Chroma vector database.

## Your local models

- Chat / generation: `qwen3.5:4b`
- Embeddings: `qwen3-embedding:0.6b`

The project uses the embedding model only to convert text into vectors and the chat model to generate answers from retrieved context. They serve different purposes and are not interchangeable.

## Project layout

- `data/`: demo knowledge base built from the professional profile details you have shared.
- `pure_python/`: explicit RAG stages using Python, HTTP requests to Ollama, and Chroma; no LangChain.
- `langchain_rag/`: the same pipeline expressed with LangChain components.

See the folder READMEs for setup, commands, architecture, and guided walkthroughs.

## Requirements

Python 3.11+, Ollama running locally, and the two models listed above. The examples default to `http://localhost:11434`.

## Quick start

```bash
ollama serve
ollama pull qwen3-embedding:0.6b
ollama pull qwen3.5:4b

python -m venv .venv
source .venv/bin/activate
pip install -r pure_python/requirements.txt
python -m pure_python.ingest
python -m pure_python.ask "What backend technologies does Anand use?"
```

For the LangChain version, install `langchain_rag/requirements.txt`, then run its ingestion and ask commands as documented in `langchain_rag/README.md`.

## Learning path

1. Read `data/anand_profile.md` and understand the source documents.
2. Run ingestion and inspect the chunks stored in Chroma.
3. Ask a question and inspect retrieved chunks before reading the generated answer.
4. Change chunk size, overlap, and top-k; compare retrieval quality.
5. Run the same questions through both implementations and compare the pipeline stages.

## Privacy

The sample knowledge base contains only professional details shared in the conversation, for demonstration. Review it before publishing or adding more personal data. Do not put secrets, credentials, tokens, or private contact information in the knowledge base.

## Important distinction

The `pure_python` version is framework-free in the RAG/orchestration sense: you can see and control chunking, embedding requests, vector insertion, similarity retrieval, prompt construction, and generation. It still uses the Chroma database client and `requests` as infrastructure libraries. It is not a from-scratch vector database implementation.
