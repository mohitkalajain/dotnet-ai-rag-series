using System.Text.Json;
using KnowledgeRag.Application.Features.Chat;
using KnowledgeRag.Application.Features.Search;
using MediatR;

namespace KnowledgeRag.Api.Endpoints;

public sealed record AskRequest(string Question, List<ChatHistoryItem>? History = null);

public static class ChatEndpoints
{
    private static readonly JsonSerializerOptions Json = new(JsonSerializerDefaults.Web);

    public static IEndpointRouteBuilder MapChatEndpoints(this IEndpointRouteBuilder routes)
    {
        var group = routes.MapGroup("/chat").WithTags("Chat");

        // Complete answer as JSON
        group.MapPost("/ask", async (AskRequest body, ISender sender, CancellationToken ct) =>
                TypedResults.Ok(await sender.Send(new AskQuestionQuery(body.Question, body.History), ct)))
            .WithName("Ask")
            .WithSummary("Answer a question from the indexed documents, with citations.");

        // Streaming answer as Server-Sent Events:
        //   data: {"type":"sources","sources":[...]}
        //   data: {"type":"token","token":"Refunds"}
        //   ...
        //   data: {"type":"done"}
        group.MapPost("/ask/stream", async (AskRequest body, ISender sender, HttpContext http, CancellationToken ct) =>
            {
                var stream = sender.CreateStream(new StreamAnswerQuery(body.Question, body.History), ct);
                await using var enumerator = stream.GetAsyncEnumerator(ct);

                // Pull the first event BEFORE writing headers, so validation errors still
                // become a proper 400 ProblemDetails response.
                if (!await enumerator.MoveNextAsync()) return;

                http.Response.ContentType = "text/event-stream";
                http.Response.Headers.CacheControl = "no-cache";
                http.Response.Headers["X-Accel-Buffering"] = "no"; // disable proxy buffering (nginx)

                do
                {
                    await http.Response.WriteAsync($"data: {JsonSerializer.Serialize(enumerator.Current, Json)}\n\n", ct);
                    await http.Response.Body.FlushAsync(ct);
                } while (await enumerator.MoveNextAsync());
            })
            .WithName("AskStream");

        // Retrieval only — see exactly which chunks a question would use
        routes.MapGet("/search", async (string q, int? topK, ISender sender, CancellationToken ct) =>
                TypedResults.Ok(await sender.Send(new SearchChunksQuery(q, topK ?? 5), ct)))
            .WithTags("Search")
            .WithName("Search");

        return routes;
    }
}
