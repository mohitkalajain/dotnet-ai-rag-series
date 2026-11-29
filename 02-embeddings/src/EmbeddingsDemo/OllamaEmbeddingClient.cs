using System.Net.Http.Json;
using System.Text.Json;

namespace EmbeddingsDemo;

/// <summary>
/// Calls Ollama's /api/embed endpoint. Accepts a batch of inputs and returns one vector per input.
/// </summary>
public sealed class OllamaEmbeddingClient(HttpClient http, string model)
{
    private static readonly JsonSerializerOptions Json = new(JsonSerializerDefaults.Web);

    // nomic-embed-text was trained with task prefixes. Using them noticeably improves retrieval.
    public const string DocumentPrefix = "search_document: ";
    public const string QueryPrefix = "search_query: ";

    public async Task<float[][]> EmbedAsync(IReadOnlyList<string> inputs, CancellationToken ct = default)
    {
        if (inputs.Count == 0) return [];

        using var response = await http.PostAsJsonAsync("/api/embed", new { model, input = inputs }, Json, ct);
        response.EnsureSuccessStatusCode();

        var body = await response.Content.ReadFromJsonAsync<EmbedResponse>(Json, ct)
                   ?? throw new InvalidOperationException("Empty embedding response.");
        return body.Embeddings;
    }

    public async Task<float[]> EmbedAsync(string input, CancellationToken ct = default)
        => (await EmbedAsync([input], ct))[0];

    public Task<float[]> EmbedQueryAsync(string query, CancellationToken ct = default)
        => EmbedAsync(QueryPrefix + query, ct);

    public Task<float[][]> EmbedDocumentsAsync(IEnumerable<string> docs, CancellationToken ct = default)
        => EmbedAsync(docs.Select(d => DocumentPrefix + d).ToList(), ct);

    private sealed record EmbedResponse(string Model, float[][] Embeddings);
}
