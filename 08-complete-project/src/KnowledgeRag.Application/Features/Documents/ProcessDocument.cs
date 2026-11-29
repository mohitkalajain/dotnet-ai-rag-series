using KnowledgeRag.Application.Abstractions;
using KnowledgeRag.Application.Common;
using KnowledgeRag.Domain.Entities;
using KnowledgeRag.Domain.Enums;
using MediatR;
using Microsoft.EntityFrameworkCore;
using Microsoft.Extensions.Logging;
using Microsoft.Extensions.Options;

namespace KnowledgeRag.Application.Features.Documents;

/// <summary>
/// The ingestion pipeline: chunk → embed (in batches) → replace chunks → mark Ready.
/// Sent by the Hangfire job; Hangfire provides retries if this throws.
/// </summary>
public sealed record ProcessDocumentCommand(Guid DocumentId) : IRequest;

public sealed class ProcessDocumentHandler(
    IApplicationDbContext db,
    ITextChunker chunker,
    IEmbeddingService embeddings,
    IOptions<RagOptions> options,
    TimeProvider clock,
    ILogger<ProcessDocumentHandler> logger) : IRequestHandler<ProcessDocumentCommand>
{
    public async Task Handle(ProcessDocumentCommand request, CancellationToken cancellationToken)
    {
        var document = await db.Documents
                           .Include(d => d.Chunks)
                           .FirstOrDefaultAsync(d => d.Id == request.DocumentId, cancellationToken)
                       ?? throw new NotFoundException(nameof(Document), request.DocumentId);

        if (document.Status == DocumentStatus.Ready)
        {
            logger.LogInformation("Document {DocumentId} is already processed; skipping.", document.Id);
            return;
        }

        document.MarkProcessing();
        await db.SaveChangesAsync(cancellationToken);

        try
        {
            var chunks = chunker.Chunk(document.Content);
            var batchSize = options.Value.EmbeddingBatchSize;
            var entities = new List<DocumentChunk>(chunks.Count);

            foreach (var batch in chunks.Chunk(batchSize))
            {
                var vectors = await embeddings.EmbedDocumentsAsync(batch.Select(c => c.Text).ToList(), cancellationToken);
                if (vectors.Count != batch.Length)
                    throw new InvalidOperationException($"Expected {batch.Length} embeddings, got {vectors.Count}.");

                entities.AddRange(batch.Select((c, i) =>
                    DocumentChunk.Create(document.Id, c.Index, c.Heading, c.Text, vectors[i], embeddings.ModelName)));
            }

            document.CompleteIngestion(entities, clock.GetUtcNow());
            await db.SaveChangesAsync(cancellationToken);

            logger.LogInformation("Document {DocumentId} ingested: {ChunkCount} chunks.", document.Id, entities.Count);
        }
        catch (Exception ex) when (ex is not OperationCanceledException)
        {
            logger.LogError(ex, "Ingestion failed for document {DocumentId}.", document.Id);
            document.MarkFailed(ex.Message);
            await db.SaveChangesAsync(CancellationToken.None);
            throw; // let Hangfire retry
        }
    }
}
