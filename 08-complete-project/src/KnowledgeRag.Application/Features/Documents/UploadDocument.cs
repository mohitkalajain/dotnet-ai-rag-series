using System.Security.Cryptography;
using System.Text;
using FluentValidation;
using KnowledgeRag.Application.Abstractions;
using KnowledgeRag.Domain.Entities;
using MediatR;
using Microsoft.EntityFrameworkCore;

namespace KnowledgeRag.Application.Features.Documents;

public sealed record UploadDocumentCommand(string Title, string FileName, string Content) : IRequest<UploadDocumentResult>;

public sealed record UploadDocumentResult(Guid DocumentId, string Status, bool AlreadyExisted);

public sealed class UploadDocumentValidator : AbstractValidator<UploadDocumentCommand>
{
    private static readonly string[] AllowedExtensions = [".md", ".markdown", ".txt"];
    public const int MaxContentLength = 2_000_000; // ~2 MB of text

    public UploadDocumentValidator()
    {
        RuleFor(x => x.Title).NotEmpty().MaximumLength(200);
        RuleFor(x => x.FileName)
            .NotEmpty()
            .Must(f => AllowedExtensions.Contains(Path.GetExtension(f), StringComparer.OrdinalIgnoreCase))
            .WithMessage($"Only {string.Join(", ", AllowedExtensions)} files are supported.");
        RuleFor(x => x.Content).NotEmpty().MaximumLength(MaxContentLength);
    }
}

public sealed class UploadDocumentHandler(IApplicationDbContext db, IIngestionQueue queue, TimeProvider clock)
    : IRequestHandler<UploadDocumentCommand, UploadDocumentResult>
{
    public async Task<UploadDocumentResult> Handle(UploadDocumentCommand request, CancellationToken cancellationToken)
    {
        var content = request.Content.Replace("\r\n", "\n");
        var hash = Convert.ToHexString(SHA256.HashData(Encoding.UTF8.GetBytes(content)));

        // Idempotency: uploading the same content twice does not create duplicate vectors.
        var existing = await db.Documents.AsNoTracking()
            .Where(d => d.ContentHash == hash)
            .Select(d => new { d.Id, d.Status })
            .FirstOrDefaultAsync(cancellationToken);

        if (existing is not null)
            return new UploadDocumentResult(existing.Id, existing.Status.ToString(), AlreadyExisted: true);

        var document = Document.Create(request.Title, request.FileName, content, hash, clock.GetUtcNow());
        db.Documents.Add(document);
        await db.SaveChangesAsync(cancellationToken);

        // Embedding can take seconds to minutes — never do it inside the HTTP request.
        queue.Enqueue(document.Id);

        return new UploadDocumentResult(document.Id, document.Status.ToString(), AlreadyExisted: false);
    }
}
