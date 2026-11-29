using System.Text.Json;

namespace RagEvaluation;

/// <summary>One stored item: an id, the original text, its vector and arbitrary metadata.</summary>
public sealed record VectorRecord(string Id, string Text, float[] Vector, Dictionary<string, string> Metadata);

/// <summary>A search hit.</summary>
public sealed record SearchResult(VectorRecord Record, float Score);

public interface IVectorStore
{
    void Upsert(VectorRecord record);
    bool Delete(string id);
    IReadOnlyList<SearchResult> Search(float[] query, int topK = 5, Func<VectorRecord, bool>? filter = null, float minScore = float.MinValue);
    int Count { get; }
}

/// <summary>
/// Exact (brute-force) nearest-neighbour search.
/// Vectors are normalised on insert so that cosine similarity becomes a cheap dot product.
/// Search is O(n · d): perfect for up to ~100k vectors, then you want an ANN index (see Part 04).
/// </summary>
public sealed class InMemoryVectorStore(int dimensions) : IVectorStore
{
    private readonly Dictionary<string, VectorRecord> _records = new();
    private readonly ReaderWriterLockSlim _lock = new();

    public int Count
    {
        get { _lock.EnterReadLock(); try { return _records.Count; } finally { _lock.ExitReadLock(); } }
    }

    public void Upsert(VectorRecord record)
    {
        if (record.Vector.Length != dimensions)
            throw new ArgumentException($"Expected {dimensions} dimensions, got {record.Vector.Length}.");

        var normalised = record with { Vector = Normalize(record.Vector) };
        _lock.EnterWriteLock();
        try { _records[record.Id] = normalised; }
        finally { _lock.ExitWriteLock(); }
    }

    public bool Delete(string id)
    {
        _lock.EnterWriteLock();
        try { return _records.Remove(id); }
        finally { _lock.ExitWriteLock(); }
    }

    public IReadOnlyList<SearchResult> Search(float[] query, int topK = 5, Func<VectorRecord, bool>? filter = null, float minScore = float.MinValue)
    {
        if (query.Length != dimensions)
            throw new ArgumentException($"Expected {dimensions} dimensions, got {query.Length}.");

        var q = Normalize(query);

        // A min-heap of size K: the root is the worst of the current best K.
        // Keeps memory at O(K) and avoids sorting all n scores.
        var heap = new PriorityQueue<VectorRecord, float>(topK + 1);

        _lock.EnterReadLock();
        try
        {
            foreach (var record in _records.Values)
            {
                if (filter is not null && !filter(record)) continue;

                var score = Dot(q, record.Vector);
                if (score < minScore) continue;

                heap.Enqueue(record, score);
                if (heap.Count > topK) heap.Dequeue(); // drop the lowest score
            }
        }
        finally { _lock.ExitReadLock(); }

        var results = new List<SearchResult>(heap.Count);
        while (heap.TryDequeue(out var record, out var score)) results.Add(new SearchResult(record, score));
        results.Reverse(); // highest score first
        return results;
    }

    // ---------- persistence: so you don't re-embed on every run ----------

    public async Task SaveAsync(string path, CancellationToken ct = default)
    {
        List<VectorRecord> snapshot;
        _lock.EnterReadLock();
        try { snapshot = _records.Values.ToList(); }
        finally { _lock.ExitReadLock(); }

        await using var file = File.Create(path);
        await JsonSerializer.SerializeAsync(file, snapshot, cancellationToken: ct);
    }

    public static async Task<InMemoryVectorStore> LoadAsync(string path, int dimensions, CancellationToken ct = default)
    {
        var store = new InMemoryVectorStore(dimensions);
        await using var file = File.OpenRead(path);
        var records = await JsonSerializer.DeserializeAsync<List<VectorRecord>>(file, cancellationToken: ct) ?? [];
        foreach (var r in records) store.Upsert(r);
        return store;
    }

    // ---------- maths ----------

    private static float Dot(ReadOnlySpan<float> a, ReadOnlySpan<float> b)
    {
        float sum = 0;
        for (var i = 0; i < a.Length; i++) sum += a[i] * b[i];
        return sum;
    }

    private static float[] Normalize(ReadOnlySpan<float> v)
    {
        var magnitude = MathF.Sqrt(Dot(v, v));
        var result = new float[v.Length];
        if (magnitude == 0) return result;
        for (var i = 0; i < v.Length; i++) result[i] = v[i] / magnitude;
        return result;
    }
}
