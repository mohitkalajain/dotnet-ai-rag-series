-- Enable the extension (once per database)
CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS document_chunks (
    id          BIGSERIAL PRIMARY KEY,
    source      TEXT        NOT NULL,
    chunk_index INT         NOT NULL,
    content     TEXT        NOT NULL,
    embedding   VECTOR(768) NOT NULL,           -- dimension must match the embedding model
    model       TEXT        NOT NULL,           -- never mix models in one column
    created_at  TIMESTAMPTZ NOT NULL DEFAULT now(),
    UNIQUE (source, chunk_index)
);

-- HNSW index for cosine distance. m = graph connectivity, ef_construction = build-time accuracy.
CREATE INDEX IF NOT EXISTS ix_document_chunks_embedding
    ON document_chunks USING hnsw (embedding vector_cosine_ops)
    WITH (m = 16, ef_construction = 64);

-- A normal B-tree index makes metadata filters cheap.
CREATE INDEX IF NOT EXISTS ix_document_chunks_source ON document_chunks (source);
