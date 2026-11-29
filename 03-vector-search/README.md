# Part 03 — Vector Search from Scratch

> **Series:** AI, RAG & Vector Databases with .NET · **Previous:** [Part 02](../02-embeddings/README.md) · **Next:** [Part 04 — pgvector](../04-pgvector/README.md)

In Part 02 we searched four sentences by computing four cosine similarities. Real systems hold thousands to millions of vectors, need metadata filters, and must not re-embed everything on every restart. Before reaching for a database, we will build a small vector store ourselves. Once you have written one, every vector database's API will look familiar.

## What you will learn

- The interface every vector store exposes: upsert, delete, search
- Exact k-nearest-neighbour (k-NN) search with a bounded heap
- Pre-normalising vectors so cosine becomes a dot product
- Metadata filtering and score thresholds
- Why brute force stops scaling, and what ANN indexes (HNSW, IVF) do about it

## 1. The shape of a vector store

Strip any vector database down and you get this:

```csharp
public sealed record VectorRecord(string Id, string Text, float[] Vector, Dictionary<string, string> Metadata);
public sealed record SearchResult(VectorRecord Record, float Score);

public interface IVectorStore
{
    void Upsert(VectorRecord record);
    bool Delete(string id);
    IReadOnlyList<SearchResult> Search(float[] query, int topK = 5,
        Func<VectorRecord, bool>? filter = null, float minScore = float.MinValue);
}
```

Three design decisions worth noting:

- **Store the text with the vector.** A vector by itself is useless to an LLM; the search must return the text to put in the prompt.
- **Metadata travels with each record.** Source file, page number, tenant id, created date — anything you might filter or cite on.
- **Upsert, not insert.** Re-ingesting a changed document should replace its old vectors, keyed by a stable id.

## 2. Normalise once, search cheaply

Cosine similarity divides by both magnitudes. If every stored vector has length 1 — and we normalise the query too — cosine similarity *is* the dot product:

```csharp
public void Upsert(VectorRecord record)
{
    var normalised = record with { Vector = Normalize(record.Vector) };
    _records[record.Id] = normalised;
}
```

That saves two square roots and two passes per comparison. Production databases do the same; pgvector's inner-product operator (`<#>`) is the fast path for normalised vectors.

## 3. Top-K with a bounded heap

The naive approach scores every record, sorts all of them, and takes the first K. Sorting n items is O(n log n) and allocates a list of n scores. We only need K, so we keep a **min-heap of size K**: the root is the worst of our current best. Each new score either beats the root (swap it in) or is discarded.

```csharp
var heap = new PriorityQueue<VectorRecord, float>(topK + 1);
foreach (var record in _records.Values)
{
    if (filter is not null && !filter(record)) continue;
    var score = Dot(q, record.Vector);
    if (score < minScore) continue;

    heap.Enqueue(record, score);
    if (heap.Count > topK) heap.Dequeue(); // evict the lowest score
}
```

.NET's `PriorityQueue<TElement, TPriority>` dequeues the *smallest* priority first, which is exactly what a "keep the largest K" heap needs. At the end we drain it and reverse to get best-first order.

## 4. Filters and thresholds

Two knobs every retrieval system needs:

- **Filters** restrict the candidate set *before* ranking: "only search the shipping docs", "only this customer's tickets". In the example, prefix a question with `shipping:` to try it.
- **A minimum score** stops weak matches from reaching the LLM. Without it, a question with no good answer still returns the "least bad" K chunks, and the model may try to answer from them. Tune the threshold on real queries; for `nomic-embed-text` on our sample data, relevant hits usually score well above irrelevant ones, but the exact cut-off is dataset-specific.

## 5. Persistence

Embedding is the slow part. The example saves the index to `vector-index.json` after the first run and loads it afterwards:

```csharp
await store.SaveAsync("vector-index.json");
var store = await InMemoryVectorStore.LoadAsync("vector-index.json", dimensions: 768);
```

JSON is fine for a demo; for anything real, the database in Part 04 takes over.

## 6. Run it

```bash
cd 03-vector-search/src/VectorSearch
dotnet run
```

```
Indexed   4 paragraphs from refund-policy.md
Indexed   4 paragraphs from shipping.md
...
> how long do I have to send something back?
  0.7xx  [refund-policy.md] ## Eligibility Customers can request a full refund within 30 days…
```

Try questions that use different words from the documents: "my parcel hasn't moved in a week", "do points disappear?", "is water damage covered?".

## 7. Where brute force breaks

Run the benchmark (no Ollama needed):

```bash
dotnet run -- --benchmark
```

Indicative numbers from a Debug build on a small cloud VM:

```
   1,000 vectors →     3.33 ms per query
  10,000 vectors →    29.71 ms per query
 100,000 vectors →   313.38 ms per query
```

A Release build with SIMD (`TensorPrimitives`) is several times faster, but the curve stays **linear**. At a few million vectors, exact search is too slow for interactive use.

## 8. Approximate Nearest Neighbour (ANN)

ANN indexes trade a small amount of accuracy (recall) for orders-of-magnitude speed:

| Index | Idea | Strengths | Weaknesses |
|-------|------|-----------|------------|
| **HNSW** (Hierarchical Navigable Small World) | A multi-layer graph; search greedily hops from coarse layers to fine ones | Excellent recall and latency; no training step | Higher memory; slower inserts |
| **IVF** (Inverted File) | Cluster vectors with k-means; search only the nearest clusters | Low memory; fast build | Needs training data; recall depends on `probes` |
| **Flat** | Brute force (what we built) | 100% recall | O(n) |

Rule of thumb: under ~100k vectors, flat search is fine and simplest. Beyond that, use HNSW. pgvector supports both HNSW and IVFFlat — which is where we go next.

## Key takeaways

- A vector store is a map from id → (text, vector, metadata) plus a top-K search.
- Normalise vectors once; then cosine similarity is just a dot product.
- Use a bounded heap for top-K, filters to narrow candidates, and a threshold to drop weak matches.
- Brute force is exact but linear; ANN indexes like HNSW make search sub-linear.

---

**Next:** [Part 04 — Vector Databases with PostgreSQL + pgvector →](../04-pgvector/README.md)
