# AI, RAG & Vector Databases with .NET — From Zero to Production

A step-by-step article series that takes you from "what is an LLM?" to a complete, production-shaped **Retrieval-Augmented Generation (RAG) API** built with .NET, Clean Architecture, CQRS, PostgreSQL + pgvector and locally hosted models via Ollama.

Every article lives in its own folder with:

- `README.md` — the article itself (theory + walkthrough)
- `src/` — a runnable example that you can `dotnet run`

No cloud keys, no paid APIs. Everything runs on your machine.

## Series index

| # | Article | What you build |
|---|---------|----------------|
| 01 | [AI & LLM Fundamentals for .NET Developers](01-ai-llm-fundamentals/README.md) | A typed Ollama client: chat, system prompts, streaming, JSON output |
| 02 | [Embeddings: Turning Text into Numbers](02-embeddings/README.md) | Generate embeddings and measure semantic similarity |
| 03 | [Vector Search from Scratch](03-vector-search/README.md) | An in-memory vector store with top-K cosine search |
| 04 | [Vector Databases with PostgreSQL + pgvector](04-pgvector/README.md) | Store, index (HNSW) and query vectors in Postgres |
| 05 | [Chunking: Preparing Documents for Retrieval](05-chunking/README.md) | Fixed-size, sentence and recursive chunkers with overlap |
| 06 | [Your First RAG Pipeline](06-basic-rag/README.md) | Ingest a folder, retrieve, ground the LLM, cite sources |
| 07 | [Advanced RAG Techniques](07-advanced-rag/README.md) | Query rewriting, hybrid search (RRF), LLM re-ranking |
| 08 | [The Complete Project: A RAG API with Clean Architecture](08-complete-project/README.md) | .NET Web API · MediatR · FluentValidation · EF Core · pgvector · Hangfire · Polly |
| 09 | [Evaluating and Shipping RAG to Production](09-evaluation-production/README.md) | A retrieval evaluation harness (Hit Rate, MRR) + production checklist |

Read them in order — each article builds on the vocabulary and code of the previous one, but every `src/` folder is self-contained so you can jump straight to any example.

## Prerequisites

- [.NET 9 SDK](https://dotnet.microsoft.com/download) (the target framework is set once in `Directory.Build.props`; change it to `net10.0` if you prefer the LTS)
- [Docker](https://www.docker.com/) (for Ollama and PostgreSQL)
- ~8 GB RAM free for the local models

## Quick start

```bash
# 1. Start Ollama + PostgreSQL (pgvector)
docker compose up -d

# 2. Pull the models used throughout the series
docker exec -it ai-series-ollama ollama pull llama3.2
docker exec -it ai-series-ollama ollama pull nomic-embed-text

# 3. Run any example
cd 01-ai-llm-fundamentals/src/HelloOllama
dotnet run
```

Already have Ollama installed natively? Skip the container — the examples talk to `http://localhost:11434` either way.

## Models used

| Purpose | Model | Why |
|---------|-------|-----|
| Chat / generation | `llama3.2` (3B) | Small, fast, good instruction following |
| Embeddings | `nomic-embed-text` | 768 dimensions, strong retrieval quality, runs on CPU |

Both are configurable in each example via `appsettings.json` or environment variables.

## Repository layout

```
.
├── docker-compose.yml          # Ollama + Postgres/pgvector
├── docker/initdb/              # Creates the pgvector extension on first start
├── Directory.Build.props       # Shared build settings (target framework, nullable, etc.)
├── .github/workflows/build.yml # CI: builds every example on each push
├── 01-ai-llm-fundamentals/
├── 02-embeddings/
├── 03-vector-search/
├── 04-pgvector/
├── 05-chunking/
├── 06-basic-rag/
├── 07-advanced-rag/
├── 08-complete-project/
├── 09-evaluation-production/
└── sample-data/                # Markdown documents used by the RAG examples
```

## License

MIT — use the code and articles freely; attribution appreciated.
