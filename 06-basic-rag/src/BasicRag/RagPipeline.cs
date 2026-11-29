using System.Text;

namespace BasicRag;

public sealed record RagOptions(int TopK = 4, float MinScore = 0.45f, double Temperature = 0.1);

public sealed record Citation(int Number, string Source, string? Heading, float Score);

public sealed record RagAnswer(string Question, IReadOnlyList<Citation> Citations, IAsyncEnumerable<string> AnswerStream);

/// <summary>
/// The whole RAG loop in one class:
///   INGEST:  document → chunks → embeddings → vector store
///   QUERY:   question → embedding → top-K chunks → grounded prompt → LLM → answer + citations
/// </summary>
public sealed class RagPipeline(
    OllamaEmbeddingClient embedder,
    OllamaChatClient chat,
    InMemoryVectorStore store,
    ITextChunker chunker,
    RagOptions options)
{
    private const string SystemPrompt = """
        You are the Northwind Store support assistant.
        Answer the user's question using ONLY the numbered context passages provided.
        Rules:
        - If the context does not contain the answer, reply exactly: "I don't know based on the available documents."
        - Do not use outside knowledge, do not guess.
        - Cite the passages you used with their numbers in square brackets, e.g. [1] or [2][3].
        - Be concise: at most 4 sentences.
        """;

    // ---------------------------------------------------------------
    // INGEST
    // ---------------------------------------------------------------
    public async Task<int> IngestAsync(string source, string text, CancellationToken ct = default)
    {
        var chunks = chunker.Chunk(text.Replace("\r\n", "\n"));
        if (chunks.Count == 0) return 0;

        var vectors = await embedder.EmbedDocumentsAsync(chunks.Select(c => c.Text), ct);
        for (var i = 0; i < chunks.Count; i++)
        {
            store.Upsert(new VectorRecord(
                Id: $"{source}#{chunks[i].Index}",
                Text: chunks[i].Text,
                Vector: vectors[i],
                Metadata: new()
                {
                    ["source"] = source,
                    ["heading"] = chunks[i].Heading ?? ""
                }));
        }
        return chunks.Count;
    }

    // ---------------------------------------------------------------
    // QUERY
    // ---------------------------------------------------------------
    public async Task<RagAnswer> AskAsync(string question, CancellationToken ct = default)
    {
        // 1. Retrieve
        var queryVector = await embedder.EmbedQueryAsync(question, ct);
        var hits = store.Search(queryVector, options.TopK, minScore: options.MinScore);

        // 2. Short-circuit: nothing relevant → don't even call the LLM.
        if (hits.Count == 0)
            return new RagAnswer(question, [], Single("I don't know based on the available documents."));

        // 3. Augment: build a grounded prompt with numbered passages
        var citations = hits.Select((h, i) => new Citation(
            i + 1, h.Record.Metadata["source"], NullIfEmpty(h.Record.Metadata["heading"]), h.Score)).ToList();

        var prompt = BuildUserPrompt(question, hits);

        // 4. Generate (streamed)
        var stream = chat.StreamAsync(
            [ChatMessage.System(SystemPrompt), ChatMessage.User(prompt)],
            new ChatOptions(options.Temperature), ct);

        return new RagAnswer(question, citations, stream);
    }

    public static string BuildUserPrompt(string question, IReadOnlyList<SearchResult> hits)
    {
        var sb = new StringBuilder();
        sb.AppendLine("Context passages:");
        sb.AppendLine();
        for (var i = 0; i < hits.Count; i++)
        {
            sb.AppendLine($"[{i + 1}] (source: {hits[i].Record.Metadata["source"]})");
            sb.AppendLine(hits[i].Record.Text);
            sb.AppendLine();
        }
        sb.AppendLine("---");
        sb.AppendLine($"Question: {question}");
        sb.AppendLine("Answer (with citations):");
        return sb.ToString();
    }

    private static string? NullIfEmpty(string s) => string.IsNullOrWhiteSpace(s) ? null : s;

    private static async IAsyncEnumerable<string> Single(string text)
    {
        await Task.CompletedTask;
        yield return text;
    }
}
