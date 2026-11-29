# Part 07 — Advanced RAG Techniques

> **Series:** AI, RAG & Vector Databases with .NET · **Previous:** [Part 06](../06-basic-rag/README.md) · **Next:** [Part 08 — Complete Project](../08-complete-project/README.md)

Part 06 ended with a list of failure modes. This article fixes the three most common ones with techniques used in production RAG systems — each implemented in plain C#, so you can see exactly what it costs and what it buys.

| Failure | Technique |
|---------|-----------|
| Exact terms, codes and numbers are missed | **Hybrid search** (vector + BM25, fused with RRF) |
| Follow-ups and vague questions retrieve badly | **Query transformation** (rewriting, multi-query) |
| The best chunk is ranked 6th | **Re-ranking** (retrieve wide, re-score narrow) |

## 1. Hybrid search

### Why vectors alone are not enough

Embeddings excel at paraphrase ("my parcel is stuck" ≈ "has not moved for 7 days") but are fuzzy on tokens that carry exact meaning: SKUs, error codes, prices, names, acronyms. Keyword search is the opposite. Combining them covers both.

### BM25 in 40 lines

[`Bm25Index.cs`](src/AdvancedRag/Bm25Index.cs) implements the ranking function behind Lucene and Elasticsearch:

```
score(D, Q) = Σ IDF(q) · tf(q,D)·(k1+1) / (tf(q,D) + k1·(1 − b + b·|D|/avgdl))
```

- **IDF** rewards rare terms ("₹149" matters more than "delivery").
- **tf saturation** (`k1 = 1.2`) stops a term repeated ten times from dominating.
- **Length normalisation** (`b = 0.75`) stops long chunks from winning just by being long.

In production you would use Postgres full-text search (`tsvector` + `ts_rank_cd`), which is what Part 08 does — the idea is identical.

### Reciprocal Rank Fusion

Cosine similarity lives in roughly 0–1; BM25 scores are unbounded. Normalising and weighting them is fiddly. **RRF** ignores scores entirely and fuses on *rank*:

```csharp
// score(d) = Σ over lists of 1 / (k + rank(d))
foreach (var list in rankedLists)
    for (var rank = 0; rank < list.Count; rank++)
        fused[list[rank].Id] = fused.GetValueOrDefault(list[rank].Id) + 1.0 / (k + rank + 1);
```

A document ranked well in *both* lists rises to the top. `k = 60` is the value from the original paper and works well almost everywhere. RRF is also how we merge results from multiple query variants (below).

## 2. Query transformation

### Standalone rewriting for conversations

```
user:      How long do UPI refunds take?
assistant: UPI and wallet refunds usually arrive within 24 hours [1].
user:      and for cards?
```

Embedding "and for cards?" retrieves noise. Before retrieval, ask the LLM to rewrite the follow-up using the history:

```csharp
var json = await chat.ChatAsync(
[
    ChatMessage.System("Rewrite the user's latest message into a single, self-contained search query ... " +
                       "Reply ONLY with JSON: {\"query\": \"...\"}"),
    ChatMessage.User($"Conversation:\n{transcript}\n\nLatest message: {followUp}")
], new ChatOptions(Temperature: 0), format: "json");
// → "How long do card refunds take?"
```

Note the JSON mode from Part 01 and the fallback to the original text if parsing fails — LLM output is input, and input must be validated.

### Multi-query expansion

Users rarely use the document's vocabulary ("send stuff back" vs "request a refund"). Generate several phrasings, retrieve for each, fuse with RRF:

```csharp
var variants = await transformer.ExpandAsync("can I send stuff back");
var lists = new List<List<Candidate>>();
foreach (var v in variants) lists.Add(await retriever.HybridAsync(v, 5));
var fused = retriever.Fuse(lists, topK: 3);
```

### Other transformations worth knowing

- **HyDE (Hypothetical Document Embeddings):** ask the LLM to write a *fake answer*, embed that instead of the question. Answers look more like documents than questions do.
- **Step-back prompting:** generate a more general question ("What is the refund policy?") alongside the specific one.
- **Decomposition:** split "points AND cash-on-delivery refunds" into two sub-queries and retrieve for each.

## 3. Re-ranking

Vector search compares two vectors computed *independently* (a "bi-encoder"). A re-ranker reads the question and the passage *together* and judges relevance directly, which is far more accurate — and far slower. So we use it on a short list:

```
retrieve top 8 (fast, recall-oriented) ──► re-rank to top 3 (slow, precision-oriented) ──► LLM
```

Our [`LlmReranker`](src/AdvancedRag/Retrieval.cs) asks the chat model for a 0–10 score in JSON, with bounded parallelism:

```csharp
using var gate = new SemaphoreSlim(maxParallel);
var scored = await Task.WhenAll(candidates.Select(async c =>
{
    await gate.WaitAsync(ct);
    try { return c with { Score = await ScoreAsync(query, c.Text, ct) }; }
    finally { gate.Release(); }
}));
```

In production, prefer a dedicated **cross-encoder** re-ranking model (for example the `bge-reranker` family, hosted behind a small API, or a managed re-ranking endpoint). They are trained for exactly this job, return calibrated scores and are much cheaper than a general chat model.

## 4. Context-quality techniques (no code, high value)

- **MMR (Maximal Marginal Relevance):** penalise candidates that are near-duplicates of ones already chosen, so the top-K covers more distinct facts.
- **Parent-document retrieval:** embed small chunks for precise matching, but send the *parent section* to the LLM for fuller context.
- **Context ordering:** models attend best to the start and end of the context. Put the strongest passages first and last ("lost in the middle").
- **Metadata filters from the query:** "warranty for kitchen appliances" → filter `category = 'warranty'` before searching.

## 5. Run it

```bash
cd 07-advanced-rag/src/AdvancedRag
dotnet run
```

You will see four demos:

1. **Vector vs keyword vs hybrid** for three questions — watch "₹149 express" (keyword wins) and "my parcel is stuck" (vector wins), and hybrid getting both right.
2. **Rewriting** "and for cards?" into a standalone query, with retrieval before and after.
3. **Multi-query expansion** of a vague question, fused with RRF.
4. **Retrieve 8 → re-rank to 3 → answer** a two-part question.

## 6. Cost vs benefit

| Technique | Extra latency | Extra LLM calls | Typical gain |
|-----------|---------------|-----------------|--------------|
| Hybrid search | ~ms | 0 | Large on codes/names/numbers |
| Standalone rewrite | 1 LLM call | 1 | Essential for chat UIs |
| Multi-query | 1 LLM call + N searches | 1 | Moderate on vague queries |
| LLM re-ranking | N LLM calls | N | Large precision gain; use a cross-encoder in prod |

Add techniques one at a time and measure each (Part 09). Hybrid search and standalone rewriting are almost always worth it; the rest depends on your data.

## Key takeaways

- Combine vector and keyword search; fuse rankings with RRF instead of normalising scores.
- Rewrite follow-up questions into standalone queries before retrieval.
- Retrieve wide for recall, re-rank narrow for precision.
- Every technique has a latency/cost price — measure before you keep it.

---

**Next:** [Part 08 — The Complete Project: A RAG API with Clean Architecture →](../08-complete-project/README.md)
