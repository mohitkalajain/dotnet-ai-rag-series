using System.Globalization;
using KnowledgeRag.Application.Abstractions;
using KnowledgeRag.Infrastructure.Persistence;
using Microsoft.EntityFrameworkCore;
using Npgsql;

namespace KnowledgeRag.Infrastructure.Search;

/// <summary>
/// Hybrid retrieval in ONE SQL round-trip:
///   semantic  = top-N by cosine distance (HNSW index)
///   keyword   = top-N by ts_rank_cd over the generated tsvector column (GIN index)
///   fused     = Reciprocal Rank Fusion: Σ 1 / (k + rank)
/// </summary>
public sealed class PgHybridSearchService(AppDbContext db, IEmbeddingService embeddings) : IHybridSearchService
{
    private const int RrfK = 60;

    private const string Sql = """
        WITH semantic AS (
            SELECT id, ROW_NUMBER() OVER (ORDER BY distance) AS rank
            FROM (
                SELECT c.id, c.embedding <=> CAST(@embedding AS vector) AS distance
                FROM document_chunks c
                WHERE c.embedding_model = @model
                ORDER BY c.embedding <=> CAST(@embedding AS vector)
                LIMIT @pool
            ) nearest
        ),
        keyword AS (
            SELECT id, ROW_NUMBER() OVER (ORDER BY score DESC) AS rank
            FROM (
                SELECT c.id, ts_rank_cd(c.search_vector, q) AS score
                FROM document_chunks c, websearch_to_tsquery('english', @query) q
                WHERE c.search_vector @@ q
                ORDER BY score DESC
                LIMIT @pool
            ) matches
        ),
        fused AS (
            SELECT COALESCE(s.id, k.id) AS id,
                   (COALESCE(1.0 / (@rrfK + s.rank), 0) + COALESCE(1.0 / (@rrfK + k.rank), 0))::float8 AS score,
                   (k.id IS NOT NULL) AS keyword_match
            FROM semantic s
            FULL OUTER JOIN keyword k ON s.id = k.id
        )
        SELECT c.id                AS "ChunkId",
               c.document_id       AS "DocumentId",
               d.title             AS "DocumentTitle",
               c.heading           AS "Heading",
               c.content           AS "Content",
               f.score             AS "Score",
               (1 - (c.embedding <=> CAST(@embedding AS vector)))::float8 AS "Similarity",
               f.keyword_match     AS "KeywordMatch"
        FROM fused f
        JOIN document_chunks c ON c.id = f.id
        JOIN documents d       ON d.id = c.document_id
        WHERE d.status = 'Ready'
        ORDER BY f.score DESC
        LIMIT @topK
        """;

    public async Task<IReadOnlyList<SearchHit>> SearchAsync(string query, float[] queryEmbedding, int topK, int candidatePool, CancellationToken ct = default)
    {
        // Pass the vector as pgvector's text literal "[0.1,0.2,...]" and CAST in SQL.
        // This keeps raw SQL independent of client-side type mapping.
        var vectorLiteral = "[" + string.Join(",", queryEmbedding.Select(f => f.ToString("R", CultureInfo.InvariantCulture))) + "]";

        var rows = await db.Database
            .SqlQueryRaw<SearchRow>(Sql,
                new NpgsqlParameter("embedding", vectorLiteral),
                new NpgsqlParameter("model", embeddings.ModelName),
                new NpgsqlParameter("query", query),
                new NpgsqlParameter("pool", candidatePool),
                new NpgsqlParameter("rrfK", RrfK),
                new NpgsqlParameter("topK", topK))
            .ToListAsync(ct);

        return rows.Select(r => new SearchHit(r.ChunkId, r.DocumentId, r.DocumentTitle, r.Heading, r.Content, r.Score, r.Similarity, r.KeywordMatch))
                   .ToList();
    }

    private sealed class SearchRow
    {
        public Guid ChunkId { get; set; }
        public Guid DocumentId { get; set; }
        public string DocumentTitle { get; set; } = "";
        public string? Heading { get; set; }
        public string Content { get; set; } = "";
        public double Score { get; set; }
        public double Similarity { get; set; }
        public bool KeywordMatch { get; set; }
    }
}
