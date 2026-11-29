# Part 04 — Vector Databases with PostgreSQL + pgvector

> **Series:** AI, RAG & Vector Databases with .NET · **Previous:** [Part 03](../03-vector-search/README.md) · **Next:** [Part 05 — Chunking](../05-chunking/README.md)

Our in-memory store works, but it lives in one process, loses data on crash without a manual save, and scans every vector. A vector database fixes all three. In this article we use **PostgreSQL with the pgvector extension**: vectors become just another column, next to the relational data you already have.

## What you will learn

- Choosing a vector database (pgvector vs Qdrant vs Azure AI Search and friends)
- Setting up pgvector and the `vector(n)` column type
- Distance operators and how they map to similarity
- Building an HNSW index and tuning `m`, `ef_construction` and `ef_search`
- Batched, idempotent upserts and filtered search from C# with Npgsql

## 1. Which vector database?

| Option | Model | Good fit when |
|--------|-------|---------------|
| **PostgreSQL + pgvector** | Extension to a relational DB | You already run Postgres; you want vectors, metadata and transactions in one place |
| **Qdrant / Weaviate / Milvus** | Dedicated vector DB | Very large collections, advanced filtering/quantisation needs, separate scaling |
| **Azure AI Search / Elasticsearch / OpenSearch** | Search engine with vectors | You also need mature full-text search, faceting, managed cloud ops |
| **SQL Server 2025 / Azure SQL** | Native `VECTOR` type | You are standardised on Microsoft SQL |

For most .NET teams starting out, pgvector is the pragmatic choice: one database, ACID transactions, joins against your existing tables, EF Core support (Part 08), and it comfortably handles millions of vectors with HNSW.

## 2. Setup

The `docker-compose.yml` at the repo root runs `pgvector/pgvector:pg17`, a Postgres image with the extension pre-installed:

```bash
docker compose up -d postgres
```

Enable the extension once per database:

```sql
CREATE EXTENSION IF NOT EXISTS vector;
```

## 3. The schema

[`schema.sql`](src/PgVectorDemo/schema.sql):

```sql
CREATE TABLE IF NOT EXISTS document_chunks (
    id          BIGSERIAL PRIMARY KEY,
    source      TEXT        NOT NULL,
    chunk_index INT         NOT NULL,
    content     TEXT        NOT NULL,
    embedding   VECTOR(768) NOT NULL,
    model       TEXT        NOT NULL,
    created_at  TIMESTAMPTZ NOT NULL DEFAULT now(),
    UNIQUE (source, chunk_index)
);
```

- `VECTOR(768)` enforces the dimension: inserting a 1024-dimension vector fails loudly instead of corrupting search.
- `model` records which embedding model produced the vector (rule #1 from Part 02).
- `UNIQUE (source, chunk_index)` gives every chunk a natural key so re-ingestion is an upsert.

## 4. Distance operators

| Operator | Meaning | Index ops class | Similarity |
|----------|---------|-----------------|------------|
| `<->` | Euclidean (L2) distance | `vector_l2_ops` | lower = closer |
| `<=>` | Cosine distance (`1 - cosine similarity`) | `vector_cosine_ops` | `1 - distance` |
| `<#>` | **Negative** inner product | `vector_ip_ops` | `-1 × value` |

pgvector returns *distances*, so we `ORDER BY embedding <=> $query` ascending. The operator in your query **must** match the ops class of the index, otherwise Postgres silently falls back to a sequential scan.

## 5. The HNSW index

```sql
CREATE INDEX ON document_chunks USING hnsw (embedding vector_cosine_ops)
WITH (m = 16, ef_construction = 64);
```

| Parameter | When | Effect |
|-----------|------|--------|
| `m` | Build time | Max connections per node. Higher = better recall, more memory. 16 is a good default |
| `ef_construction` | Build time | Candidate list size while building. Higher = better graph, slower build |
| `hnsw.ef_search` | Query time | Candidate list size while searching. Higher = better recall, slower queries. Default 40; must be ≥ your `LIMIT` |

Set `ef_search` per query with `SET LOCAL` inside a transaction so it does not leak to other queries sharing the pooled connection:

```csharp
await using var tx = await conn.BeginTransactionAsync(ct);
await new NpgsqlCommand($"SET LOCAL hnsw.ef_search = {efSearch}", conn, tx).ExecuteNonQueryAsync(ct);
```

**IVFFlat** is the alternative index (`USING ivfflat ... WITH (lists = 100)`). It builds faster and uses less memory but must be created *after* loading representative data, and recall depends on `ivfflat.probes`. Prefer HNSW unless build time or memory is a constraint.

## 6. Talking to pgvector from C#

Two packages: `Npgsql` and `Pgvector`. Register the type mapping on the data source:

```csharp
var builder = new NpgsqlDataSourceBuilder(connectionString);
builder.UseVector();
await using var dataSource = builder.Build();
```

After running `CREATE EXTENSION`, call `conn.ReloadTypesAsync()` so Npgsql discovers the newly created `vector` type.

### Batched, idempotent upsert

[`ChunkRepository.UpsertAsync`](src/PgVectorDemo/ChunkRepository.cs) sends all chunks of a document in one `NpgsqlBatch` inside a transaction, then deletes any leftover chunks from a previous, longer version of the same document:

```csharp
var command = new NpgsqlBatchCommand("""
    INSERT INTO document_chunks (source, chunk_index, content, embedding, model)
    VALUES ($1, $2, $3, $4, $5)
    ON CONFLICT (source, chunk_index)
    DO UPDATE SET content = EXCLUDED.content, embedding = EXCLUDED.embedding, ...
    """);
command.Parameters.Add(new NpgsqlParameter { Value = new Vector(embeddings[i]) });
```

For bulk loads of hundreds of thousands of rows, use binary `COPY` (`conn.BeginBinaryImport`) instead — it is the fastest way into Postgres.

### Search

```sql
SELECT id, source, chunk_index, content, embedding <=> $1 AS distance
FROM document_chunks
WHERE model = $2
ORDER BY embedding <=> $1
LIMIT $3
```

`ORDER BY <distance> LIMIT k` is the exact shape the HNSW index accelerates.

## 7. Filtering with an ANN index

Filters and approximate indexes interact in a subtle way. HNSW finds the `ef_search` nearest candidates *first*, then Postgres applies the `WHERE` clause. If your filter is very selective (say 1% of rows), most candidates are thrown away and you can get **fewer than K results**.

Mitigations, in order of preference:

1. **pgvector 0.8+ iterative scans** — `SET hnsw.iterative_scan = relaxed_order;` makes the index keep searching until enough rows pass the filter.
2. Raise `hnsw.ef_search` for filtered queries.
3. For a small number of high-cardinality tenants, use **partial indexes** (`CREATE INDEX ... WHERE tenant_id = 42`) or table partitioning.

## 8. Run it

```bash
docker compose up -d
cd 04-pgvector/src/PgVectorDemo
dotnet run
```

The program creates the schema, ingests `sample-data/`, answers three questions, runs a filtered search, and prints `EXPLAIN ANALYZE`. With our tiny dataset Postgres will often choose a sequential scan — the planner correctly decides that reading 16 rows is cheaper than walking a graph. To see the index in action, insert a few thousand rows or temporarily run `SET enable_seqscan = off;`.

Inspect the data directly:

```bash
docker exec -it ai-series-postgres psql -U rag -d ragdb \
  -c "SELECT source, chunk_index, left(content, 60) FROM document_chunks ORDER BY source, chunk_index;"
```

## Key takeaways

- pgvector turns Postgres into a capable vector database with a single extension.
- Store the model name and enforce the dimension in the column type.
- Match the query operator to the index ops class (`<=>` ↔ `vector_cosine_ops`).
- HNSW is the default index; tune `ef_search` for the recall/latency trade-off.
- Selective filters need iterative scans, a higher `ef_search` or partial indexes.

---

**Next:** [Part 05 — Chunking: Preparing Documents for Retrieval →](../05-chunking/README.md)
