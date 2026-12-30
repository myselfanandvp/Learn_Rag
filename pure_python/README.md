# Pure Python RAG — understand every step

This implementation deliberately avoids LangChain and other RAG orchestration frameworks. The code exposes each stage so you can learn what RAG actually does. It uses **Ollama** for local model inference, **Chroma** as the persistent vector database, and **requests** for HTTP calls.

## 1. Architecture

```text
                 OFFLINE / INGESTION
 data/*.md,*.txt -> load_documents -> split_text -> chunks
                                      |
                              Ollama /api/embed
                                      |
                              embedding vectors
                                      |
                         Chroma collection.upsert

                 ONLINE / QUESTION
 user question -> Ollama /api/embed -> query vector
                                      |
                              Chroma collection.query
                                      |
                       top-k chunks + source metadata
                                      |
                       build context-aware prompt
                                      |
                         Ollama /api/chat
                                      |
                              grounded answer
```

RAG has two separate phases. Ingestion prepares searchable knowledge ahead of time. Query-time retrieval finds relevant chunks and supplies them to the language model. The language model does not magically search your files; the application retrieves context and includes it in the prompt.

## 2. Requirements

- Python 3.11 or newer.
- Ollama installed and running on the host.
- Models: `qwen3-embedding:0.6b` and `qwen3.5:4b`.
- Internet is not required after Python dependencies and Ollama models are installed.

Start Ollama if it is not already running:

```bash
ollama serve
ollama list
```

Pull models if needed:

```bash
ollama pull qwen3-embedding:0.6b
ollama pull qwen3.5:4b
```

## 3. Install

Run from the repository root:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r pure_python/requirements.txt
```

On Windows PowerShell, activate with `.venv\\Scripts\\Activate.ps1`.

## 4. Ingest documents

```bash
python -m pure_python.ingest
```

The program recursively reads Markdown and text files under `data/`, splits each file into overlapping chunks, asks Ollama to embed the chunks in a batch, then upserts vectors and metadata into `.chroma/pure_python/`. Stable IDs make repeated ingestion idempotent for unchanged chunk positions. If you edit or remove source documents, old IDs for removed chunks are not automatically deleted in this introductory version; reset the local database directory to rebuild cleanly.

## 5. Ask questions

```bash
python -m pure_python.ask "Which Python backend frameworks does Anand know?"
python -m pure_python.ask "What is Anand currently learning about AI?" --top-k 5
python -m pure_python.ask "Which university did Anand attend?"
```

The final question is intentionally unanswerable from the demo corpus. A good RAG system should say the source does not contain that information rather than invent an answer.

The CLI prints retrieved chunks and source metadata before the model answer. This is important for learning: you can distinguish a retrieval problem (wrong or missing chunks) from a generation problem (the model ignores or misuses good context).

## 6. Read the code in this order

1. `config.py`: paths, models, and tunable parameters.
2. `chunking.py`: file loading and overlapping text windows.
3. `ollama_client.py`: raw HTTP requests to Ollama's embedding and chat APIs.
4. `vector_store.py`: Chroma collection, upsert, and nearest-neighbor query.
5. `ingest.py`: orchestration of the offline ingestion pipeline.
6. `ask.py`: orchestration of query embedding, retrieval, prompt assembly, and answer generation.

## 7. Important concepts

### Embedding model versus chat model

The embedding model converts text into a numeric vector that represents semantic features. The chat model reads natural-language context and generates an answer. This demo uses the same embedding model for both document chunks and user questions. This is essential: query and document vectors must be produced by the same compatible embedding model and configuration. The chat model is separate.

### Chunking

A full document is often too large or too unfocused to retrieve as one unit. Chunking creates smaller passages. Overlap preserves some context across adjacent chunk boundaries. This demo uses character counts for simplicity, not token counts. Change `RAG_CHUNK_SIZE` and `RAG_CHUNK_OVERLAP` to experiment.

### Vector similarity and distance

Chroma stores vectors and retrieves nearest neighbors. The collection is configured for cosine distance. Smaller distance means more similar under this metric; it is not a probability or confidence score. Do not interpret a distance of 0.2 as 80% certainty.

### Top-k

Top-k controls how many chunks are retrieved. A low value can omit useful context; a high value can add noise and consume context window. Compare values such as 2, 4, and 6.

### Grounding

The prompt tells the chat model to use only retrieved context and admit when information is missing. Prompt instructions help, but they are not a mathematical guarantee. Evaluate answers and inspect retrieved evidence.

## 8. Configuration

Environment variables (optional):

| Variable | Default | Meaning |
|---|---|---|
| `OLLAMA_URL` | `http://localhost:11434` | Ollama base URL |
| `OLLAMA_EMBED_MODEL` | `qwen3-embedding:0.6b` | Embedding model |
| `OLLAMA_CHAT_MODEL` | `qwen3.5:4b` | Generation model |
| `RAG_CHUNK_SIZE` | `700` | Approximate characters per chunk |
| `RAG_CHUNK_OVERLAP` | `120` | Approximate overlapping characters |
| `RAG_TOP_K` | `4` | Retrieved chunks |

Example:

```bash
RAG_TOP_K=6 python -m pure_python.ask "Describe the technology stack."
```

## 9. Experiments

- Set overlap to 0 and ask a question whose answer is near a chunk boundary.
- Try chunk sizes 250, 500, 700, and 1200.
- Compare top-k 1, 2, 4, and 8.
- Ask a question using synonyms not present in the document; compare semantic retrieval with keyword matching.
- Add a second Markdown document and rerun ingestion.
- Inspect the printed source and distance for each retrieved chunk.
- Compare answers with the LangChain implementation using the same source corpus and settings.

## 10. Troubleshooting

- **Connection refused:** start Ollama and check `curl http://localhost:11434/api/tags`.
- **Model not found:** run the relevant `ollama pull` command and check `ollama list`.
- **Empty collection:** run ingestion before asking.
- **Slow first response:** local models may need time to load into memory.
- **Dimension mismatch:** do not change embedding models in an existing collection. Delete `.chroma/pure_python/` and ingest again with one consistent embedding model.

## Limitations (intentional)

This is a teaching demo, not a production service. It uses character-based chunking, no reranker, no access control, no document update/delete reconciliation, and no automated evaluation set. It supports local Markdown and text files only. The application code is framework-free, but Chroma remains a vector database dependency.
