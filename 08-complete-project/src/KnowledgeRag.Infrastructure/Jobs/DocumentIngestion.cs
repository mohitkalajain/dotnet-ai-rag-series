using Hangfire;
using KnowledgeRag.Application.Abstractions;
using KnowledgeRag.Application.Features.Documents;
using MediatR;

namespace KnowledgeRag.Infrastructure.Jobs;

/// <summary>Hangfire implementation of the Application's ingestion queue port.</summary>
public sealed class HangfireIngestionQueue(IBackgroundJobClient jobs) : IIngestionQueue
{
    public string Enqueue(Guid documentId) =>
        jobs.Enqueue<DocumentIngestionJob>(job => job.RunAsync(documentId, CancellationToken.None));
}

/// <summary>
/// A thin job: all the logic lives in the ProcessDocumentCommand handler,
/// so it is testable without Hangfire. Hangfire adds persistence, retries and a dashboard.
/// </summary>
public sealed class DocumentIngestionJob(ISender sender)
{
    [AutomaticRetry(Attempts = 3, DelaysInSeconds = new[] { 15, 60, 300 })]
    [DisableConcurrentExecution(timeoutInSeconds: 600)]
    public Task RunAsync(Guid documentId, CancellationToken cancellationToken) =>
        sender.Send(new ProcessDocumentCommand(documentId), cancellationToken);
}
