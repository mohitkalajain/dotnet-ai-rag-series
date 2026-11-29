using KnowledgeRag.Domain.Enums;

namespace KnowledgeRag.Domain.Entities;

/// <summary>
/// Aggregate root: an uploaded document and the chunks derived from it.
/// State transitions are enforced here, not in handlers.
/// </summary>
public sealed class Document
{
    private readonly List<DocumentChunk> _chunks = [];

    private Document() { } // EF Core

    public Guid Id { get; private set; }
    public string Title { get; private set; } = string.Empty;
    public string FileName { get; private set; } = string.Empty;
    public string Content { get; private set; } = string.Empty;
    public string ContentHash { get; private set; } = string.Empty;
    public DocumentStatus Status { get; private set; }
    public string? Error { get; private set; }
    public DateTimeOffset CreatedAt { get; private set; }
    public DateTimeOffset? ProcessedAt { get; private set; }
    public IReadOnlyCollection<DocumentChunk> Chunks => _chunks.AsReadOnly();

    public static Document Create(string title, string fileName, string content, string contentHash, DateTimeOffset now)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(title);
        ArgumentException.ThrowIfNullOrWhiteSpace(content);

        return new Document
        {
            Id = Guid.CreateVersion7(),
            Title = title.Trim(),
            FileName = fileName,
            Content = content,
            ContentHash = contentHash,
            Status = DocumentStatus.Pending,
            CreatedAt = now
        };
    }

    public void MarkProcessing()
    {
        Status = DocumentStatus.Processing;
        Error = null;
    }

    /// <summary>Replaces all chunks atomically — re-ingestion never leaves stale vectors behind.</summary>
    public void CompleteIngestion(IEnumerable<DocumentChunk> chunks, DateTimeOffset now)
    {
        if (Status != DocumentStatus.Processing)
            throw new InvalidOperationException($"Cannot complete ingestion from status {Status}.");

        _chunks.Clear();
        _chunks.AddRange(chunks);
        Status = DocumentStatus.Ready;
        ProcessedAt = now;
    }

    public void MarkFailed(string error)
    {
        Status = DocumentStatus.Failed;
        Error = error.Length > 2000 ? error[..2000] : error;
    }

    public void ResetForReprocessing()
    {
        Status = DocumentStatus.Pending;
        Error = null;
    }
}
