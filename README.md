# Document Manager

A RAG-powered document Q&A API and chat UI. Upload PDFs or paste text, embed it into a local vector store, and ask questions grounded in your own documents — with chat sessions, retrieval context, and a live vector explorer.

Built as a portfolio project to demonstrate end-to-end retrieval-augmented generation: ingestion, chunking, embeddings, similarity search, and LLM answering behind a FastAPI service.

---

## Features

- **PDF → Markdown ingestion** via PyMuPDF (`pymupdf4llm`)
- **Document CRUD** stored in SQLite
- **RAG pipeline**: recursive chunking → OpenAI-compatible embeddings → ChromaDB
- **Context-aware chat** with session history persisted in SQLite
- **OpenRouter** as the LLM / embedding gateway (swap models via env)
- **Web UI** for chat, document management, and vector-store inspection (Chart.js / Plotly)
- **Background message persistence** so chat responses stay snappy

---

## Tech stack

| Layer | Tools |
| --- | --- |
| API | FastAPI, Uvicorn, Pydantic, Starlette |
| LLM | OpenRouter (OpenAI SDK), streaming-ready client |
| RAG | LangChain text splitters, OpenAIEmbeddings, Chroma |
| Storage | SQLite (documents, sessions, messages) + Chroma persistence |
| Parsing | pymupdf4llm |
| Frontend | Vanilla HTML/CSS/JS + Chart.js / Plotly |
| Packaging | Python 3.12+, `uv` |

---

## How it works

```
PDF / text  →  SQLite documents
                    ↓
            chunk (500 / overlap 200)
                    ↓
            embed → ChromaDB
                    ↓
User question → retrieve top-k chunks → inject into prompt → LLM reply
                    ↓
            save user + assistant messages (session history)
```

1. Add a document (paste text or parse a PDF).
2. Trigger `/api/rag/create-chunk` to chunk and embed all documents into Chroma.
3. Send a chat message; the app retrieves relevant chunks, formats them as context, and calls the configured model via OpenRouter.
4. Replies are stored against a chat session for multi-turn history.

---

## Project structure

```
src/document_manager/
├── main.py                 # FastAPI app, env, DI wiring
├── router.py / endpoint.py # REST API routes
├── models.py               # Pydantic schemas
├── repository.py           # SQLite data access
├── db.py                   # DB connection + schema
├── LLM/open_router.py      # Chat client + RAG prompt assembly
├── rag/
│   ├── ingest.py           # Document → chunks → embeddings
│   ├── chunker.py
│   ├── embeder.py
│   ├── retriever.py
│   └── vectors.py
├── helper/                 # Context formatting, background enqueue
├── Prompts/system_prompt.md
└── static/index.html       # Chat + vector UI
```

---

## Quick start

### Prerequisites

- Python 3.12+
- [uv](https://github.com/astral-sh/uv) (recommended) or pip
- An [OpenRouter](https://openrouter.ai/) API key

### Setup

```bash
git clone https://github.com/<your-username>/document-manager.git
cd document-manager

# Install dependencies
uv sync
# or: pip install -e .
```

Create a `.env` in the project root:

```env
OPENROUTER_API_KEY=your_openrouter_api_key
OPENROUTER_URL=https://openrouter.ai/api/v1
DEFAULT_MODEL=openai/gpt-4o-mini
DEFAULT_EMBEDDING_MODEL=text-embedding-3-large
DEFAULT_RETRIEVAL_K=10
VECTOR_DB_NAME=data/vector_db
```

### Run

```bash
uv run uvicorn document_manager.main:app --reload --app-dir src
```

Open [http://127.0.0.1:8000](http://127.0.0.1:8000) for the UI, or [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs) for interactive API docs.

---

## API overview

| Method | Path | Description |
| --- | --- | --- |
| `POST` | `/api/sessions` | Create a chat session |
| `GET` | `/api/sessions` | List sessions |
| `DELETE` | `/api/sessions/{id}` | Delete a session |
| `GET` | `/api/sessions/{id}/chats` | Session message history |
| `POST` | `/api/chat` | Ask a question (RAG + LLM) |
| `GET` / `POST` | `/api/documents` | List / create documents |
| `POST` | `/api/documents/parse-pdf` | Upload PDF → Markdown |
| `GET` / `DELETE` | `/api/documents/{id}` | Fetch / delete a document |
| `POST` | `/api/rag/create-chunk` | Rebuild vector index from documents |
| `GET` | `/api/rag/vectors` | Inspect stored vectors |

Example chat request:

```bash
curl -X POST http://127.0.0.1:8000/api/chat \
  -H "Content-Type: application/json" \
  -d '{"prompt": "What does this document say about X?", "session_id": "<session-id>"}'
```

---

## What this showcases

- Designing a small but complete **RAG system** (ingest → embed → retrieve → generate)
- Building a typed **FastAPI** service with dependency injection and background tasks
- Using **vector search** (Chroma) alongside relational storage (SQLite)
- Integrating **provider-agnostic LLMs** through OpenRouter
- Shipping a usable **browser UI** for demos without a heavy frontend framework

---

## License

MIT (or your preferred license)

---

Built by [Ali Dehghan](mailto:ali.dehghan.work@gmail.com)
