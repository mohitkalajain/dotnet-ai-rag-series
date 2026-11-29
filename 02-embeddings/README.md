# Part 02 — Embeddings: Turning Text into Numbers

> **Series:** AI, RAG & Vector Databases with .NET · **Previous:** [Part 01](../01-ai-llm-fundamentals/README.md) · **Next:** [Part 03 — Vector Search](../03-vector-search/README.md)

Part 01 ended with a problem: the model does not know our data, and we need a way to find the *relevant* parts of our data for any question. Keyword search fails the moment a user writes "get my money back" while the document says "refund". Embeddings solve this by representing meaning as geometry.

## What you will learn

- What an embedding is and where it comes from
- Cosine similarity, dot product and Euclidean distance — and when to use each
- Generating embeddings in C# with Ollama and `nomic-embed-text`
- Task prefixes, batching and normalisation
- Rules that will save you from painful bugs later

## 1. Meaning as a point in space

An **embedding model** maps a piece of text to a fixed-length array of floats — a vector. `nomic-embed-text` produces 768 numbers for any input, whether it is one word or a page.

```
"How do I get my money back?"  →  [0.0123, -0.0456, 0.0789, ... 768 values]
```

The model is trained so that texts with similar meaning land close together in this 768-dimensional space. No single dimension means "refund-ness"; meaning is spread across all of them. What matters is *distance between points*.

An intuition in 2D:

```
        ▲
 refund │   • "refund policy"
        │  • "money back"
        │
        │                     • "delivery time"
        │                    • "when will it arrive"
        └──────────────────────────────────────► shipping
```

## 2. Measuring similarity

| Metric | Formula | Range | Use when |
|--------|---------|-------|----------|
| **Cosine similarity** | `a·b / (‖a‖‖b‖)` | -1 … 1 (higher = closer) | The default for text embeddings |
| **Dot product** | `Σ aᵢbᵢ` | unbounded | Vectors are already normalised (then equals cosine, cheaper) |
| **Euclidean (L2)** | `√Σ(aᵢ-bᵢ)²` | 0 … ∞ (lower = closer) | Some models are trained for it; rare for text |

Cosine similarity ignores vector length and only looks at direction, which is what we want: a long paragraph and a short sentence about refunds should still match.

The implementation is three loops ([`VectorMath.cs`](src/EmbeddingsDemo/VectorMath.cs)):

```csharp
public static float CosineSimilarity(ReadOnlySpan<float> a, ReadOnlySpan<float> b)
{
    var denominator = Magnitude(a) * Magnitude(b);
    return denominator == 0 ? 0 : Dot(a, b) / denominator;
}
```

> **Performance tip:** in production, use `TensorPrimitives.CosineSimilarity` from the `System.Numerics.Tensors` package. It is SIMD-accelerated and several times faster than a scalar loop. We keep the loop here so the maths stays visible.

## 3. Generating embeddings with Ollama

```bash
docker exec -it ai-series-ollama ollama pull nomic-embed-text
```

The `/api/embed` endpoint accepts a single string or an array, so batching is free:

```csharp
public async Task<float[][]> EmbedAsync(IReadOnlyList<string> inputs, CancellationToken ct = default)
{
    using var response = await http.PostAsJsonAsync("/api/embed", new { model, input = inputs }, Json, ct);
    response.EnsureSuccessStatusCode();
    var body = await response.Content.ReadFromJsonAsync<EmbedResponse>(Json, ct);
    return body!.Embeddings;
}
```

Always batch when ingesting documents. One request with 32 inputs is dramatically faster than 32 requests.

## 4. Task prefixes: a small change with a big effect

`nomic-embed-text` was trained with *instruction prefixes*. Documents should be embedded as `search_document: <text>` and questions as `search_query: <text>`:

```csharp
public Task<float[]> EmbedQueryAsync(string query) => EmbedAsync(QueryPrefix + query);
public Task<float[][]> EmbedDocumentsAsync(IEnumerable<string> docs)
    => EmbedAsync(docs.Select(d => DocumentPrefix + d).ToList());
```

This asymmetry exists because a question ("Can I return it?") and its answer ("Refunds are issued within 30 days") look very different as text. Demo 4 prints the score with and without prefixes so you can see the difference for yourself. Other models use different conventions (E5 uses `query:`/`passage:`, many OpenAI-style models use none) — always read the model card.

## 5. Running the demos

```bash
cd 02-embeddings/src/EmbeddingsDemo
dotnet run
```

The similarity matrix (demo 2) is the "aha" moment. Sentences 0 and 1 ("get my money back" / "refund policy") share no meaningful keywords yet score high; so do 2 and 3. Sentence 4 ("the bank is on the river bank") scores low against everything.

Demo 3 is a complete semantic search in a dozen lines: embed four facts, embed the question, sort by cosine similarity. *That is the retrieval half of RAG.* Everything in Parts 03–07 is about doing this well at scale.

## 6. Rules to live by

1. **Never mix models.** Vectors from different models (or different versions of one model) live in different spaces. Comparing them is meaningless. Store the model name next to every vector.
2. **The dimension is fixed per model.** `nomic-embed-text` = 768. Your database column will be `vector(768)`; changing models means re-embedding everything.
3. **Embed what you will search.** Garbage (HTML tags, navigation menus, boilerplate footers) in the text produces garbage vectors. Clean first.
4. **Embedding models have input limits.** Long inputs are truncated silently. This is one reason we chunk documents (Part 05).
5. **Similarity scores are relative, not absolute.** A score of 0.62 is not "62% relevant". Thresholds must be tuned per model and per dataset.

## Key takeaways

- An embedding is a vector that captures meaning; similar meaning → nearby vectors.
- Cosine similarity is the standard way to compare text embeddings.
- Batch your requests and use the model's task prefixes.
- Vectors are only comparable within the same model and dimension.

---

**Next:** [Part 03 — Vector Search from Scratch →](../03-vector-search/README.md)
