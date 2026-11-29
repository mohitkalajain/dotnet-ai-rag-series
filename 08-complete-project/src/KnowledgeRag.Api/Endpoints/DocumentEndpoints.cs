using KnowledgeRag.Application.Features.Documents;
using MediatR;
using Microsoft.AspNetCore.Mvc;

namespace KnowledgeRag.Api.Endpoints;

public sealed record UploadTextRequest(string Title, string FileName, string Content);

public static class DocumentEndpoints
{
    public static IEndpointRouteBuilder MapDocumentEndpoints(this IEndpointRouteBuilder routes)
    {
        var group = routes.MapGroup("/documents").WithTags("Documents");

        // Multipart upload: curl -F "file=@refund-policy.md" -F "title=Refund policy" .../api/documents
        group.MapPost("/", async (IFormFile file, [FromForm] string? title, ISender sender, CancellationToken ct) =>
            {
                using var reader = new StreamReader(file.OpenReadStream());
                var content = await reader.ReadToEndAsync(ct);
                var result = await sender.Send(new UploadDocumentCommand(
                    string.IsNullOrWhiteSpace(title) ? Path.GetFileNameWithoutExtension(file.FileName) : title,
                    file.FileName,
                    content), ct);
                return TypedResults.Accepted($"/api/documents/{result.DocumentId}", result);
            })
            .DisableAntiforgery()
            .WithName("UploadDocument")
            .WithSummary("Upload a Markdown or text file. Ingestion runs in the background.");

        // JSON upload — handy for scripts and the .http file
        group.MapPost("/text", async (UploadTextRequest body, ISender sender, CancellationToken ct) =>
            {
                var result = await sender.Send(new UploadDocumentCommand(body.Title, body.FileName, body.Content), ct);
                return TypedResults.Accepted($"/api/documents/{result.DocumentId}", result);
            })
            .WithName("UploadText");

        group.MapGet("/", async (ISender sender, CancellationToken ct) =>
                TypedResults.Ok(await sender.Send(new GetDocumentsQuery(), ct)))
            .WithName("ListDocuments");

        group.MapGet("/{id:guid}", async (Guid id, ISender sender, CancellationToken ct) =>
                TypedResults.Ok(await sender.Send(new GetDocumentByIdQuery(id), ct)))
            .WithName("GetDocument");

        group.MapPost("/{id:guid}/reprocess", async (Guid id, ISender sender, CancellationToken ct) =>
            {
                await sender.Send(new ReprocessDocumentCommand(id), ct);
                return TypedResults.Accepted($"/api/documents/{id}");
            })
            .WithName("ReprocessDocument");

        group.MapDelete("/{id:guid}", async (Guid id, ISender sender, CancellationToken ct) =>
            {
                await sender.Send(new DeleteDocumentCommand(id), ct);
                return TypedResults.NoContent();
            })
            .WithName("DeleteDocument");

        return routes;
    }
}
