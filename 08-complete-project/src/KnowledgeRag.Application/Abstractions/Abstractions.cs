using KnowledgeRag.Domain.Entities;
using Microsoft.EntityFrameworkCore;

namespace KnowledgeRag.Application.Abstractions;

// ---------------------------------------------------------------------------
// Ports. The Application layer defines WHAT it needs; Infrastructure decides HOW.
// Swapping Ollama for Azure OpenAI, or pgvector for Qdrant, touches only Infrastructure.
// ---------------------------------------------------------------------------

public interface IApplicationDbContext
{
    DbSet<Document> Documents { get; }
    DbSet<DocumentChunk> DocumentChunks { get; }
    Task<int> SaveChangesAsync(CancellationToken cancellationToken = default);
}

public interface IEmbeddingService
{
    string ModelName { get; }
    int Dimensions { get; }
    Task<IReadOnlyList<float[]>> EmbedDocumentsAsync(IReadOnlyList<string> texts, CancellationToken ct = default);
    Task<float[]> EmbedQueryAsync(string query, CancellationToken ct = default);
}

public sealed record ChatTurn(string Role, string Content)
{
    public static ChatTurn System(string c) => new("system", c);
    public static ChatTurn User(string c) => new("user", c);
    public static ChatTurn Assistant(string c) => new("assistant", c);
}

public interface IChatService
{
    string ModelName { get; }
    Task<string> CompleteAsync(IReadOnlyList<ChatTurn> messages, double temperature, CancellationToken ct = default);
    Task<T?> CompleteJsonAsync<T>(IReadOnlyList<ChatTurn> messages, CancellationToken ct = default) where T : class;
    IAsyncEnumerable<string> StreamAsync(IReadOnlyList<ChatTurn> messages, double temperature, CancellationToken ct = default);
}

public sealed record SearchHit(
    Guid ChunkId,
    Guid DocumentId,
    string DocumentTitle,
    string? Heading,
    string Content,
    double Score,          // fused RRF score — used for ranking
    double Similarity,     // cosine similarity — used for the relevance threshold
    bool KeywordMatch);

public interface IHybridSearchService
{
    Task<IReadOnlyList<SearchHit>> SearchAsync(string query, float[] queryEmbedding, int topK, int candidatePool, CancellationToken ct = default);
}

public sealed record TextChunk(string Text, int Index, string? Heading = null);

public interface ITextChunker
{
    IReadOnlyList<TextChunk> Chunk(string text);
}

/// <summary>Queues a document for background ingestion (implemented with Hangfire).</summary>
public interface IIngestionQueue
{
    string Enqueue(Guid documentId);
}
