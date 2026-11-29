using System.Net.Http.Json;
using System.Runtime.CompilerServices;
using System.Text.Json;
using System.Text.Json.Serialization;

namespace RagEvaluation;

/// <summary>A chat message. Role is "system", "user" or "assistant".</summary>
public sealed record ChatMessage(string Role, string Content)
{
    public static ChatMessage System(string content) => new("system", content);
    public static ChatMessage User(string content) => new("user", content);
    public static ChatMessage Assistant(string content) => new("assistant", content);
}

/// <summary>Sampling options. Lower temperature = more deterministic output.</summary>
public sealed record ChatOptions(double Temperature = 0.7, int? NumPredict = null);

/// <summary>
/// A minimal, dependency-free client for Ollama's /api/chat endpoint.
/// We deliberately use raw HttpClient so you can see exactly what goes over the wire.
/// </summary>
public sealed class OllamaChatClient(HttpClient http, string model)
{
    private static readonly JsonSerializerOptions Json = new(JsonSerializerDefaults.Web)
    {
        DefaultIgnoreCondition = JsonIgnoreCondition.WhenWritingNull
    };

    /// <summary>Sends the whole conversation and waits for the complete answer.</summary>
    public async Task<string> ChatAsync(
        IEnumerable<ChatMessage> messages,
        ChatOptions? options = null,
        string? format = null,
        CancellationToken ct = default)
    {
        var request = BuildRequest(messages, options, stream: false, format);
        using var response = await http.PostAsJsonAsync("/api/chat", request, Json, ct);
        response.EnsureSuccessStatusCode();

        var body = await response.Content.ReadFromJsonAsync<ChatResponse>(Json, ct)
                   ?? throw new InvalidOperationException("Empty response from Ollama.");
        return body.Message?.Content ?? string.Empty;
    }

    /// <summary>
    /// Streams tokens as they are generated. Ollama returns newline-delimited JSON (NDJSON):
    /// one JSON object per line, each holding a small piece of the answer.
    /// </summary>
    public async IAsyncEnumerable<string> StreamAsync(
        IEnumerable<ChatMessage> messages,
        ChatOptions? options = null,
        [EnumeratorCancellation] CancellationToken ct = default)
    {
        var request = BuildRequest(messages, options, stream: true, format: null);
        using var httpRequest = new HttpRequestMessage(HttpMethod.Post, "/api/chat")
        {
            Content = JsonContent.Create(request, options: Json)
        };

        // ResponseHeadersRead: start reading before the full body has arrived.
        using var response = await http.SendAsync(httpRequest, HttpCompletionOption.ResponseHeadersRead, ct);
        response.EnsureSuccessStatusCode();

        await using var stream = await response.Content.ReadAsStreamAsync(ct);
        using var reader = new StreamReader(stream);

        while (await reader.ReadLineAsync(ct) is { } line)
        {
            if (string.IsNullOrWhiteSpace(line)) continue;
            var chunk = JsonSerializer.Deserialize<ChatResponse>(line, Json);
            if (chunk?.Message?.Content is { Length: > 0 } token) yield return token;
            if (chunk?.Done == true) yield break;
        }
    }

    private object BuildRequest(IEnumerable<ChatMessage> messages, ChatOptions? options, bool stream, string? format) => new
    {
        model,
        messages = messages.Select(m => new { role = m.Role, content = m.Content }),
        stream,
        format,
        options = options is null ? null : new { temperature = options.Temperature, num_predict = options.NumPredict }
    };

    private sealed record ChatResponse(ResponseMessage? Message, bool Done);
    private sealed record ResponseMessage(string Role, string Content);
}
