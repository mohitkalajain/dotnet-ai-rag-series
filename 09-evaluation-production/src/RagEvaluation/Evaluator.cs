using System.Diagnostics;
using System.Text.Json;

namespace RagEvaluation;

public sealed record GoldenItem(string Question, string Source, string MustContain);

public sealed record RetrievalReport(string Name, int K, double HitRate, double Mrr, double AvgLatencyMs, int Chunks, IReadOnlyList<string> Misses);

public sealed record JudgeReport(double Faithfulness, double Relevance, int Evaluated);

/// <summary>
/// Retrieval metrics:
///   Hit Rate@K — share of questions where a correct chunk is in the top K.
///   MRR        — mean of 1/rank of the first correct chunk (rewards ranking it FIRST).
/// A chunk is "correct" if it comes from the expected source and contains the expected fact.
/// </summary>
public sealed class Evaluator(OllamaEmbeddingClient embedder)
{
    private const int Dimensions = 768;

    public async Task<(InMemoryVectorStore Store, int Chunks)> BuildIndexAsync(ITextChunker chunker, string dataDir)
    {
        var store = new InMemoryVectorStore(Dimensions);
        var total = 0;
        foreach (var file in Directory.GetFiles(dataDir, "*.md"))
        {
            var chunks = chunker.Chunk(File.ReadAllText(file).Replace("\r\n", "\n"));
            var vectors = await embedder.EmbedDocumentsAsync(chunks.Select(c => c.Text));
            for (var i = 0; i < chunks.Count; i++)
                store.Upsert(new VectorRecord($"{Path.GetFileName(file)}#{i}", chunks[i].Text, vectors[i],
                    new() { ["source"] = Path.GetFileName(file) }));
            total += chunks.Count;
        }
        return (store, total);
    }

    public async Task<RetrievalReport> EvaluateRetrievalAsync(string name, InMemoryVectorStore store, int chunkCount, IReadOnlyList<GoldenItem> golden, int k)
    {
        double hits = 0, reciprocalRanks = 0, totalMs = 0;
        var misses = new List<string>();

        foreach (var item in golden)
        {
            var sw = Stopwatch.StartNew();
            var q = await embedder.EmbedQueryAsync(item.Question);
            var results = store.Search(q, k);
            totalMs += sw.Elapsed.TotalMilliseconds;

            var rank = results
                .Select((r, i) => (r, i))
                .FirstOrDefault(x => IsCorrect(x.r.Record, item)).i + 1;
            var found = results.Any(r => IsCorrect(r.Record, item));

            if (found)
            {
                hits++;
                reciprocalRanks += 1.0 / rank;
            }
            else
            {
                misses.Add(item.Question);
            }
        }

        return new RetrievalReport(name, k, hits / golden.Count, reciprocalRanks / golden.Count, totalMs / golden.Count, chunkCount, misses);
    }

    private static bool IsCorrect(VectorRecord record, GoldenItem item) =>
        record.Metadata["source"] == item.Source &&
        record.Text.Contains(item.MustContain, StringComparison.OrdinalIgnoreCase);

    // -----------------------------------------------------------------
    // Generation quality with an LLM-as-judge
    // -----------------------------------------------------------------
    public static async Task<JudgeReport> EvaluateAnswersAsync(
        OllamaChatClient chat, OllamaEmbeddingClient embedder, InMemoryVectorStore store, IReadOnlyList<GoldenItem> golden, int k)
    {
        double faithfulness = 0, relevance = 0;
        var json = new JsonSerializerOptions(JsonSerializerDefaults.Web);

        foreach (var item in golden)
        {
            var hits = store.Search(await embedder.EmbedQueryAsync(item.Question), k);
            var context = string.Join("\n\n", hits.Select((h, i) => $"[{i + 1}] {h.Record.Text}"));

            var answer = await chat.ChatAsync(
            [
                ChatMessage.System("Answer ONLY from the numbered context. Cite like [1]. If missing, say \"I don't know based on the available documents.\""),
                ChatMessage.User($"Context passages:\n\n{context}\n---\nQuestion: {item.Question}")
            ], new ChatOptions(0.1));

            var verdictJson = await chat.ChatAsync(
            [
                ChatMessage.System("""
                    You evaluate answers produced by a retrieval-augmented system.
                    faithfulness: 1 if EVERY claim in the answer is supported by the context, else 0.
                    relevance:    1 if the answer actually addresses the question, else 0.
                    Reply ONLY with JSON: {"faithfulness": 0 or 1, "relevance": 0 or 1, "reason": "..."}
                    """),
                ChatMessage.User($"Question: {item.Question}\n\nContext:\n{context}\n\nAnswer:\n{answer}")
            ], new ChatOptions(0), format: "json");

            var verdict = TryParse(verdictJson, json);
            faithfulness += verdict?.Faithfulness ?? 0;
            relevance += verdict?.Relevance ?? 0;
            Console.WriteLine($"  F={verdict?.Faithfulness ?? 0} R={verdict?.Relevance ?? 0}  {item.Question}");
        }

        return new JudgeReport(faithfulness / golden.Count, relevance / golden.Count, golden.Count);
    }

    private static Verdict? TryParse(string json, JsonSerializerOptions options)
    {
        try { return JsonSerializer.Deserialize<Verdict>(json, options); }
        catch (JsonException) { return null; }
    }

    private sealed record Verdict(double Faithfulness, double Relevance, string? Reason);
}
