using System.Net.Http.Json;
using System.Runtime.CompilerServices;
using System.Text.Json;
using System.Text.Json.Serialization;
using KnowledgeRag.Application.Abstractions;
using Microsoft.Extensions.Options;

namespace KnowledgeRag.Infrastructure.Ai;

public sealed class OllamaOptions
{
    public const string SectionName = "Ollama";

    public string BaseUrl { get; set; } = "http://localhost:11434";
    public string ChatModel { get; set; } = "llama3.2";
    public string EmbeddingModel { get; set; } = "nomic-embed-text";
    public int EmbeddingDimensions { get; set; } = 768;

    /// <summary>nomic-embed-text task prefixes (see Part 02). Set to empty strings for models that don't use them.</summary>
    public string DocumentPrefix { get; set; } = "search_document: ";
    public string QueryPrefix { get; set; } = "search_query: ";
}

internal static class OllamaJson
{
    public static readonly JsonSerializerOptions Options = new(JsonSerializerDefaults.Web)
    {
        DefaultIgnoreCondition = JsonIgnoreCondition.WhenWritingNull
    };
}

// =====================================================================
// Embeddings
// =====================================================================
public sealed class OllamaEmbeddingService(HttpClient http, IOptions<OllamaOptions> options) : IEmbeddingService
{
    private readonly OllamaOptions _o = options.Value;

    public string ModelName => _o.EmbeddingModel;
    public int Dimensions => _o.EmbeddingDimensions;

    public async Task<IReadOnlyList<float[]>> EmbedDocumentsAsync(IReadOnlyList<string> texts, CancellationToken ct = default)
        => await EmbedAsync(texts.Select(t => _o.DocumentPrefix + t).ToList(), ct);

    public async Task<float[]> EmbedQueryAsync(string query, CancellationToken ct = default)
        => (await EmbedAsync([_o.QueryPrefix + query], ct))[0];

    private async Task<float[][]> EmbedAsync(IReadOnlyList<string> inputs, CancellationToken ct)
    {
        if (inputs.Count == 0) return [];

        using var response = await http.PostAsJsonAsync("/api/embed", new { model = _o.EmbeddingModel, input = inputs }, OllamaJson.Options, ct);
        response.EnsureSuccessStatusCode();

        var body = await response.Content.ReadFromJsonAsync<EmbedResponse>(OllamaJson.Options, ct)
                   ?? throw new InvalidOperationException("Empty embedding response from Ollama.");

        foreach (var v in body.Embeddings)
            if (v.Length != _o.EmbeddingDimensions)
                throw new InvalidOperationException(
                    $"Model '{_o.EmbeddingModel}' returned {v.Length} dimensions but the database expects {_o.EmbeddingDimensions}.");

        return body.Embeddings;
    }

    private sealed record EmbedResponse(float[][] Embeddings);
}

// =====================================================================
// Chat
// =====================================================================
public sealed class OllamaChatService(HttpClient http, IOptions<OllamaOptions> options) : IChatService
{
    private readonly OllamaOptions _o = options.Value;

    public string ModelName => _o.ChatModel;

    public async Task<string> CompleteAsync(IReadOnlyList<ChatTurn> messages, double temperature, CancellationToken ct = default)
    {
        var result = await SendAsync(messages, temperature, format: null, ct);
        return result.Message?.Content ?? string.Empty;
    }

    public async Task<T?> CompleteJsonAsync<T>(IReadOnlyList<ChatTurn> messages, CancellationToken ct = default) where T : class
    {
        var result = await SendAsync(messages, temperature: 0, format: "json", ct);
        var content = result.Message?.Content;
        if (string.IsNullOrWhiteSpace(content)) return null;

        try { return JsonSerializer.Deserialize<T>(content, OllamaJson.Options); }
        catch (JsonException) { return null; } // model output is untrusted input
    }

    public async IAsyncEnumerable<string> StreamAsync(IReadOnlyList<ChatTurn> messages, double temperature, [EnumeratorCancellation] CancellationToken ct = default)
    {
        using var request = new HttpRequestMessage(HttpMethod.Post, "/api/chat")
        {
            Content = JsonContent.Create(BuildRequest(messages, temperature, stream: true, format: null), options: OllamaJson.Options)
        };
        using var response = await http.SendAsync(request, HttpCompletionOption.ResponseHeadersRead, ct);
        response.EnsureSuccessStatusCode();

        await using var stream = await response.Content.ReadAsStreamAsync(ct);
        using var reader = new StreamReader(stream);
        while (await reader.ReadLineAsync(ct) is { } line)
        {
            if (string.IsNullOrWhiteSpace(line)) continue;
            var chunk = JsonSerializer.Deserialize<ChatResponse>(line, OllamaJson.Options);
            if (chunk?.Message?.Content is { Length: > 0 } token) yield return token;
            if (chunk?.Done == true) yield break;
        }
    }

    private async Task<ChatResponse> SendAsync(IReadOnlyList<ChatTurn> messages, double temperature, string? format, CancellationToken ct)
    {
        using var response = await http.PostAsJsonAsync("/api/chat", BuildRequest(messages, temperature, stream: false, format), OllamaJson.Options, ct);
        response.EnsureSuccessStatusCode();
        return await response.Content.ReadFromJsonAsync<ChatResponse>(OllamaJson.Options, ct)
               ?? throw new InvalidOperationException("Empty chat response from Ollama.");
    }

    private object BuildRequest(IReadOnlyList<ChatTurn> messages, double temperature, bool stream, string? format) => new
    {
        model = _o.ChatModel,
        messages = messages.Select(m => new { role = m.Role, content = m.Content }),
        stream,
        format,
        options = new { temperature }
    };

    private sealed record ChatResponse(ChatMessageDto? Message, bool Done);
    private sealed record ChatMessageDto(string Role, string Content);
}
