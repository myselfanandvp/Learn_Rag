# LangChain RAG — same pipeline, higher-level abstractions

This folder rebuilds the same learning demo using LangChain. It shares the corpus in `../data/` but writes to a separate Chroma directory and collection so the two implementations do not overwrite each other.

## Install

From the repository root:

```bash
uv sync --extra langchain
```

This installs the base dependencies and the optional LangChain dependency group declared in the root `pyproject.toml`.

Make sure Ollama is running and these models are available:

```bash
ollama list
# qwen3-embedding:0.6b
# qwen3.5:4b
```

## Run ingestion

```bash
uv run python -m langchain_rag.ingest
```

## Ask a question

```bash
uv run python -m langchain_rag.ask "Which backend technologies does Anand use?"
uv run python -m langchain_rag.ask "What AI topics is Anand learning?" --top-k 5
uv run python -m langchain_rag.ask "What is Anand's phone number?"
```

The last question is intentionally not answerable from the source data. The model should acknowledge that the context does not provide it.

## What LangChain is doing

- `Document` represents page content plus metadata.
- `RecursiveCharacterTextSplitter` divides source documents into overlapping chunks while preferring natural separators.
- `OllamaEmbeddings` calls the local Ollama embedding model for both ingestion and query embedding.
- `Chroma.from_documents` embeds and stores the chunks in a persistent Chroma collection.
- `similarity_search_with_score` embeds the question, runs vector similarity search, and returns documents with distance scores.
- `ChatOllama` sends the context-augmented prompt to the local chat model.

LangChain reduces the amount of plumbing code, but the underlying RAG stages remain the same. Inspect the source and compare it with `../pure_python/` to see what each abstraction replaces.

## Separate persistence

LangChain uses `.chroma/langchain/` and collection `anand_profile_langchain`. The pure-Python version uses `.chroma/pure_python/`. Both use the same embedding model name by default. If you change the embedding model, rebuild the corresponding collection; vector dimensions and embedding spaces must remain compatible.

## Experiments

1. Change `RAG_CHUNK_SIZE` and `RAG_CHUNK_OVERLAP` before ingestion.
2. Compare the chunks created by LangChain with the pure Python chunker.
3. Compare top-k retrieval results for the same query.
4. Ask questions not supported by the corpus and inspect whether the model abstains.
5. Add documents under `data/` and re-ingest.

## Note about repeated ingestion

This is a compact teaching example. For a clean rebuild after changing source files or chunking parameters, remove the local `.chroma/langchain/` directory and run ingestion again. A production ingestion pipeline should track document versions and delete stale chunks explicitly.
