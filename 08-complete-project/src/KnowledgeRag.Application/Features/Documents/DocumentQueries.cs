using KnowledgeRag.Application.Abstractions;
using KnowledgeRag.Application.Common;
using KnowledgeRag.Domain.Entities;
using MediatR;
using Microsoft.EntityFrameworkCore;

namespace KnowledgeRag.Application.Features.Documents;

public sealed record DocumentSummaryDto(Guid Id, string Title, string FileName, string Status, int ChunkCount, string? Error, DateTimeOffset CreatedAt, DateTimeOffset? ProcessedAt);

public sealed record ChunkDto(int Index, string? Heading, int TokenCount, string Preview);

public sealed record DocumentDetailsDto(DocumentSummaryDto Summary, IReadOnlyList<ChunkDto> Chunks);

// ---------------------------------------------------------------- List

public sealed record GetDocumentsQuery : IRequest<IReadOnlyList<DocumentSummaryDto>>;

public sealed class GetDocumentsHandler(IApplicationDbContext db) : IRequestHandler<GetDocumentsQuery, IReadOnlyList<DocumentSummaryDto>>
{
    public async Task<IReadOnlyList<DocumentSummaryDto>> Handle(GetDocumentsQuery request, CancellationToken cancellationToken) =>
        await db.Documents.AsNoTracking()
            .OrderByDescending(d => d.CreatedAt)
            .Select(d => new DocumentSummaryDto(d.Id, d.Title, d.FileName, d.Status.ToString(),
                d.Chunks.Count, d.Error, d.CreatedAt, d.ProcessedAt))
            .ToListAsync(cancellationToken);
}

// ---------------------------------------------------------------- Details

public sealed record GetDocumentByIdQuery(Guid Id) : IRequest<DocumentDetailsDto>;

public sealed class GetDocumentByIdHandler(IApplicationDbContext db) : IRequestHandler<GetDocumentByIdQuery, DocumentDetailsDto>
{
    public async Task<DocumentDetailsDto> Handle(GetDocumentByIdQuery request, CancellationToken cancellationToken)
    {
        var summary = await db.Documents.AsNoTracking()
                          .Where(d => d.Id == request.Id)
                          .Select(d => new DocumentSummaryDto(d.Id, d.Title, d.FileName, d.Status.ToString(),
                              d.Chunks.Count, d.Error, d.CreatedAt, d.ProcessedAt))
                          .FirstOrDefaultAsync(cancellationToken)
                      ?? throw new NotFoundException(nameof(Document), request.Id);

        // Project only what we need — never load the embedding column for a listing.
        var chunks = await db.DocumentChunks.AsNoTracking()
            .Where(c => c.DocumentId == request.Id)
            .OrderBy(c => c.Index)
            .Select(c => new ChunkDto(c.Index, c.Heading, c.TokenCount,
                c.Content.Length > 160 ? c.Content.Substring(0, 160) + "…" : c.Content))
            .ToListAsync(cancellationToken);

        return new DocumentDetailsDto(summary, chunks);
    }
}

// ---------------------------------------------------------------- Delete

public sealed record DeleteDocumentCommand(Guid Id) : IRequest;

public sealed class DeleteDocumentHandler(IApplicationDbContext db) : IRequestHandler<DeleteDocumentCommand>
{
    public async Task Handle(DeleteDocumentCommand request, CancellationToken cancellationToken)
    {
        var document = await db.Documents.FirstOrDefaultAsync(d => d.Id == request.Id, cancellationToken)
                       ?? throw new NotFoundException(nameof(Document), request.Id);

        db.Documents.Remove(document); // chunks are removed by ON DELETE CASCADE
        await db.SaveChangesAsync(cancellationToken);
    }
}

// ---------------------------------------------------------------- Reprocess

/// <summary>Re-chunk and re-embed, e.g. after changing chunk size or the embedding model.</summary>
public sealed record ReprocessDocumentCommand(Guid Id) : IRequest;

public sealed class ReprocessDocumentHandler(IApplicationDbContext db, IIngestionQueue queue) : IRequestHandler<ReprocessDocumentCommand>
{
    public async Task Handle(ReprocessDocumentCommand request, CancellationToken cancellationToken)
    {
        var document = await db.Documents.FirstOrDefaultAsync(d => d.Id == request.Id, cancellationToken)
                       ?? throw new NotFoundException(nameof(Document), request.Id);

        document.ResetForReprocessing();
        await db.SaveChangesAsync(cancellationToken);
        queue.Enqueue(document.Id);
    }
}
