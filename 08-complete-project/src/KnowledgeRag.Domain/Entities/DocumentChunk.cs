namespace KnowledgeRag.Domain.Entities;

/// <summary>
/// A retrievable piece of a document. The embedding is a plain float[] in the domain;
/// Infrastructure maps it to a pgvector column.
/// </summary>
public sealed class DocumentChunk
{
    private DocumentChunk() { } // EF Core

    public Guid Id { get; private set; }
    public Guid DocumentId { get; private set; }
    public int Index { get; private set; }
    public string? Heading { get; private set; }
    public string Content { get; private set; } = string.Empty;
    public float[] Embedding { get; private set; } = [];
    public string EmbeddingModel { get; private set; } = string.Empty;
    public int TokenCount { get; private set; }

    public static DocumentChunk Create(Guid documentId, int index, string? heading, string content, float[] embedding, string embeddingModel) => new()
    {
        Id = Guid.CreateVersion7(),
        DocumentId = documentId,
        Index = index,
        Heading = heading,
        Content = content,
        Embedding = embedding,
        EmbeddingModel = embeddingModel,
        TokenCount = (content.Length + 3) / 4
    };
}
