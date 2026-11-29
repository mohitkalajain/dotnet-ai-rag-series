namespace KnowledgeRag.Application.Common;

public sealed class RagOptions
{
    public const string SectionName = "Rag";

    /// <summary>Number of chunks put into the prompt.</summary>
    public int TopK { get; set; } = 5;

    /// <summary>Candidates fetched from EACH of vector and keyword search before fusion.</summary>
    public int CandidatePool { get; set; } = 20;

    /// <summary>Chunks below this cosine similarity are never sent to the LLM.</summary>
    public double MinSimilarity { get; set; } = 0.45;

    public double Temperature { get; set; } = 0.1;

    public int ChunkMaxChars { get; set; } = 800;

    public int EmbeddingBatchSize { get; set; } = 32;

    /// <summary>Rewrite follow-up questions into standalone queries using chat history.</summary>
    public bool EnableQueryRewriting { get; set; } = true;
}

public sealed class NotFoundException(string entity, object key)
    : Exception($"{entity} '{key}' was not found.");
