using System.Text;
using System.Text.Json;

namespace AdvancedRag;

public sealed record Candidate(string Id, string Text, string Source, double Score);

// =====================================================================
// 1. HYBRID SEARCH — vector + keyword, fused with Reciprocal Rank Fusion
// =====================================================================
public sealed class HybridRetriever(OllamaEmbeddingClient embedder, InMemoryVectorStore vectors, Bm25Index keywords)
{
    private readonly Dictionary<string, (string Text, string Source)> _texts = new();

    public async Task IndexAsync(string source, IReadOnlyList<TextChunk> chunks, CancellationToken ct = default)
    {
        var embeddings = await embedder.EmbedDocumentsAsync(chunks.Select(c => c.Text), ct);
        for (var i = 0; i < chunks.Count; i++)
        {
            var id = $"{source}#{chunks[i].Index}";
            vectors.Upsert(new VectorRecord(id, chunks[i].Text, embeddings[i], new() { ["source"] = source }));
            keywords.Add(id, chunks[i].Text);
            _texts[id] = (chunks[i].Text, source);
        }
    }

    public async Task<List<Candidate>> VectorOnlyAsync(string query, int topK, CancellationToken ct = default)
    {
        var q = await embedder.EmbedQueryAsync(query, ct);
        return vectors.Search(q, topK).Select(r => ToCandidate(r.Record.Id, r.Score)).ToList();
    }

    public List<Candidate> KeywordOnly(string query, int topK) =>
        keywords.Search(query, topK).Select(r => ToCandidate(r.Id, r.Score)).ToList();

    /// <summary>
    /// Reciprocal Rank Fusion: score(d) = Σ 1 / (k + rank_i(d)).
    /// Uses only ranks, so the incomparable scales of cosine similarity and BM25 never need normalising.
    /// </summary>
    public async Task<List<Candidate>> HybridAsync(string query, int topK, int candidatesPerList = 10, int k = 60, CancellationToken ct = default)
    {
        var vectorHits = await VectorOnlyAsync(query, candidatesPerList, ct);
        var keywordHits = KeywordOnly(query, candidatesPerList);
        return Fuse([vectorHits, keywordHits], topK, k);
    }

    /// <summary>Fuse any number of ranked lists (also used for multi-query retrieval).</summary>
    public List<Candidate> Fuse(IEnumerable<List<Candidate>> rankedLists, int topK, int k = 60)
    {
        var fused = new Dictionary<string, double>();
        foreach (var list in rankedLists)
            for (var rank = 0; rank < list.Count; rank++)
                fused[list[rank].Id] = fused.GetValueOrDefault(list[rank].Id) + 1.0 / (k + rank + 1);

        return fused.OrderByDescending(x => x.Value).Take(topK).Select(x => ToCandidate(x.Key, x.Value)).ToList();
    }

    private Candidate ToCandidate(string id, double score) => new(id, _texts[id].Text, _texts[id].Source, score);
}

// =====================================================================
// 2. QUERY TRANSFORMATION — rewrite follow-ups, generate alternative phrasings
// =====================================================================
public sealed class QueryTransformer(OllamaChatClient chat)
{
    private static readonly JsonSerializerOptions Json = new(JsonSerializerDefaults.Web);

    /// <summary>Turns "and for cards?" + chat history into "How long do card refunds take at Northwind?".</summary>
    public async Task<string> RewriteAsStandaloneAsync(IReadOnlyList<ChatMessage> history, string followUp, CancellationToken ct = default)
    {
        if (history.Count == 0) return followUp;

        var transcript = string.Join("\n", history.Select(m => $"{m.Role}: {m.Content}"));
        var json = await chat.ChatAsync(
        [
            ChatMessage.System("""
                Rewrite the user's latest message into a single, self-contained search query that can be
                understood without the conversation. Keep names, numbers and product terms.
                Reply ONLY with JSON: {"query": "..."}
                """),
            ChatMessage.User($"Conversation:\n{transcript}\n\nLatest message: {followUp}")
        ], new ChatOptions(Temperature: 0), format: "json", ct: ct);

        return TryRead<RewriteResult>(json)?.Query is { Length: > 0 } q ? q : followUp;
    }

    /// <summary>Multi-query expansion: several phrasings → retrieve for each → fuse with RRF.</summary>
    public async Task<IReadOnlyList<string>> ExpandAsync(string query, int count = 3, CancellationToken ct = default)
    {
        var json = await chat.ChatAsync(
        [
            ChatMessage.System($$"""
                Generate {{count}} different phrasings of the user's search query, using synonyms and the
                vocabulary an official policy document would use. Reply ONLY with JSON: {"queries": ["...", "..."]}
                """),
            ChatMessage.User(query)
        ], new ChatOptions(Temperature: 0.3), format: "json", ct: ct);

        var variants = TryRead<ExpandResult>(json)?.Queries ?? [];
        return [query, .. variants.Where(v => !string.IsNullOrWhiteSpace(v)).Take(count)];
    }

    private static T? TryRead<T>(string json)
    {
        try { return JsonSerializer.Deserialize<T>(json, Json); }
        catch (JsonException) { return default; }
    }

    private sealed record RewriteResult(string Query);
    private sealed record ExpandResult(List<string> Queries);
}

// =====================================================================
// 3. RE-RANKING — let the LLM judge relevance of each candidate
// =====================================================================
public sealed class LlmReranker(OllamaChatClient chat, int maxParallel = 4)
{
    private static readonly JsonSerializerOptions Json = new(JsonSerializerDefaults.Web);

    /// <summary>
    /// Retrieval casts a wide net (e.g. top 10); the re-ranker reads each candidate
    /// together with the question and keeps the best few. Slower, but much more precise.
    /// </summary>
    public async Task<List<Candidate>> RerankAsync(string query, IReadOnlyList<Candidate> candidates, int topK, CancellationToken ct = default)
    {
        using var gate = new SemaphoreSlim(maxParallel);
        var scored = await Task.WhenAll(candidates.Select(async c =>
        {
            await gate.WaitAsync(ct);
            try { return c with { Score = await ScoreAsync(query, c.Text, ct) }; }
            finally { gate.Release(); }
        }));

        return scored.OrderByDescending(c => c.Score).Take(topK).ToList();
    }

    private async Task<double> ScoreAsync(string query, string passage, CancellationToken ct)
    {
        var json = await chat.ChatAsync(
        [
            ChatMessage.System("""
                You grade search results. Given a question and a passage, rate how well the passage
                helps answer the question: 0 = irrelevant, 5 = partially relevant, 10 = directly answers it.
                Reply ONLY with JSON: {"score": <integer 0-10>}
                """),
            ChatMessage.User($"Question: {query}\n\nPassage:\n{passage}")
        ], new ChatOptions(Temperature: 0), format: "json", ct: ct);

        try { return JsonSerializer.Deserialize<ScoreResult>(json, Json)?.Score ?? 0; }
        catch (JsonException) { return 0; }
    }

    private sealed record ScoreResult(double Score);
}

public static class PromptBuilder
{
    public static string Build(string question, IReadOnlyList<Candidate> context)
    {
        var sb = new StringBuilder("Context passages:\n\n");
        for (var i = 0; i < context.Count; i++)
            sb.AppendLine($"[{i + 1}] (source: {context[i].Source})\n{context[i].Text}\n");
        sb.AppendLine($"---\nQuestion: {question}\nAnswer (with citations):");
        return sb.ToString();
    }
}
