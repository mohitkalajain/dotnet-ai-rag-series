using Npgsql;
using Pgvector;

namespace PgVectorDemo;

public sealed record ChunkRow(long Id, string Source, int ChunkIndex, string Content, double Distance)
{
    /// <summary>pgvector returns cosine DISTANCE (0 = identical). Similarity = 1 - distance.</summary>
    public double Similarity => 1 - Distance;
}

public sealed class ChunkRepository(NpgsqlDataSource dataSource, string model)
{
    public async Task EnsureSchemaAsync(CancellationToken ct = default)
    {
        await using var conn = await dataSource.OpenConnectionAsync(ct);
        var sql = await File.ReadAllTextAsync(Path.Combine(AppContext.BaseDirectory, "schema.sql"), ct);
        await using (var cmd = new NpgsqlCommand(sql, conn)) await cmd.ExecuteNonQueryAsync(ct);

        // The vector type was just created; tell Npgsql to re-read the type catalogue.
        await conn.ReloadTypesAsync();
    }

    /// <summary>Upsert a batch of chunks in a single round-trip using NpgsqlBatch.</summary>
    public async Task UpsertAsync(string source, IReadOnlyList<string> contents, IReadOnlyList<float[]> embeddings, CancellationToken ct = default)
    {
        await using var conn = await dataSource.OpenConnectionAsync(ct);
        await using var tx = await conn.BeginTransactionAsync(ct);
        await using var batch = new NpgsqlBatch(conn, tx);

        for (var i = 0; i < contents.Count; i++)
        {
            var command = new NpgsqlBatchCommand("""
                INSERT INTO document_chunks (source, chunk_index, content, embedding, model)
                VALUES ($1, $2, $3, $4, $5)
                ON CONFLICT (source, chunk_index)
                DO UPDATE SET content = EXCLUDED.content, embedding = EXCLUDED.embedding,
                              model = EXCLUDED.model, created_at = now()
                """);
            command.Parameters.Add(new NpgsqlParameter { Value = source });
            command.Parameters.Add(new NpgsqlParameter { Value = i });
            command.Parameters.Add(new NpgsqlParameter { Value = contents[i] });
            command.Parameters.Add(new NpgsqlParameter { Value = new Vector(embeddings[i]) });
            command.Parameters.Add(new NpgsqlParameter { Value = model });
            batch.BatchCommands.Add(command);
        }

        // Remove chunks left over from a previous, longer version of the document.
        var cleanup = new NpgsqlBatchCommand("DELETE FROM document_chunks WHERE source = $1 AND chunk_index >= $2");
        cleanup.Parameters.Add(new NpgsqlParameter { Value = source });
        cleanup.Parameters.Add(new NpgsqlParameter { Value = contents.Count });
        batch.BatchCommands.Add(cleanup);

        await batch.ExecuteNonQueryAsync(ct);
        await tx.CommitAsync(ct);
    }

    /// <summary>
    /// k-NN search. "&lt;=&gt;" is pgvector's cosine-distance operator; ORDER BY distance LIMIT k
    /// is the exact query shape the HNSW index can accelerate.
    /// </summary>
    public async Task<List<ChunkRow>> SearchAsync(float[] query, int topK = 5, string? sourceFilter = null, int efSearch = 40, CancellationToken ct = default)
    {
        await using var conn = await dataSource.OpenConnectionAsync(ct);
        await using var tx = await conn.BeginTransactionAsync(ct);

        // ef_search = size of the candidate list during HNSW search. Higher = better recall, slower.
        // SET LOCAL scopes the setting to this transaction only.
        await using (var set = new NpgsqlCommand($"SET LOCAL hnsw.ef_search = {efSearch}", conn, tx))
            await set.ExecuteNonQueryAsync(ct);

        var sql = """
            SELECT id, source, chunk_index, content, embedding <=> $1 AS distance
            FROM document_chunks
            WHERE model = $2
            """ + (sourceFilter is null ? "" : " AND source = $4") + """

            ORDER BY embedding <=> $1
            LIMIT $3
            """;

        await using var cmd = new NpgsqlCommand(sql, conn, tx);
        cmd.Parameters.Add(new NpgsqlParameter { Value = new Vector(query) });
        cmd.Parameters.Add(new NpgsqlParameter { Value = model });
        cmd.Parameters.Add(new NpgsqlParameter { Value = topK });
        if (sourceFilter is not null) cmd.Parameters.Add(new NpgsqlParameter { Value = sourceFilter });

        var results = new List<ChunkRow>();
        await using var reader = await cmd.ExecuteReaderAsync(ct);
        while (await reader.ReadAsync(ct))
        {
            results.Add(new ChunkRow(reader.GetInt64(0), reader.GetString(1), reader.GetInt32(2), reader.GetString(3), reader.GetDouble(4)));
        }
        return results;
    }

    /// <summary>Shows the query plan so you can confirm the HNSW index is used.</summary>
    public async Task<string> ExplainAsync(float[] query, CancellationToken ct = default)
    {
        await using var conn = await dataSource.OpenConnectionAsync(ct);
        await using var cmd = new NpgsqlCommand(
            "EXPLAIN ANALYZE SELECT id FROM document_chunks ORDER BY embedding <=> $1 LIMIT 5", conn);
        cmd.Parameters.Add(new NpgsqlParameter { Value = new Vector(query) });

        var lines = new List<string>();
        await using var reader = await cmd.ExecuteReaderAsync(ct);
        while (await reader.ReadAsync(ct)) lines.Add(reader.GetString(0));
        return string.Join(Environment.NewLine, lines);
    }
}
