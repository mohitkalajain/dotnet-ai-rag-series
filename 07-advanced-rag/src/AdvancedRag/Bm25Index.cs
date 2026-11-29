using System.Text.RegularExpressions;

namespace AdvancedRag;

/// <summary>
/// A small in-memory BM25 keyword index — the classic ranking function behind
/// Lucene / Elasticsearch / Postgres-style full-text search.
///   score(D, Q) = Σ IDF(q) · tf(q,D)·(k1+1) / (tf(q,D) + k1·(1 − b + b·|D|/avgdl))
/// </summary>
public sealed partial class Bm25Index(double k1 = 1.2, double b = 0.75)
{
    private static readonly HashSet<string> StopWords =
    [
        "a", "an", "the", "and", "or", "of", "to", "in", "on", "for", "is", "are", "be", "by", "with",
        "it", "its", "my", "i", "do", "does", "can", "what", "how", "when", "will", "if", "at", "as",
        "this", "that", "from", "our", "your", "we", "you", "get", "only", "unless", "within"
    ];

    private readonly Dictionary<string, (string Text, Dictionary<string, int> TermFreq, int Length)> _docs = new();
    private readonly Dictionary<string, int> _docFreq = new();

    [GeneratedRegex(@"[\p{L}\p{N}₹]+")]
    private static partial Regex Word();

    public static IReadOnlyList<string> Tokenize(string text) =>
        Word().Matches(text.ToLowerInvariant())
              .Select(m => m.Value)
              .Where(t => t.Length > 1 && !StopWords.Contains(t))
              .ToList();

    public void Add(string id, string text)
    {
        var tokens = Tokenize(text);
        var tf = tokens.GroupBy(t => t).ToDictionary(g => g.Key, g => g.Count());
        _docs[id] = (text, tf, tokens.Count);
        foreach (var term in tf.Keys) _docFreq[term] = _docFreq.GetValueOrDefault(term) + 1;
    }

    public IReadOnlyList<(string Id, double Score)> Search(string query, int topK = 10)
    {
        if (_docs.Count == 0) return [];
        var n = _docs.Count;
        var avgLength = _docs.Values.Average(d => d.Length);
        var terms = Tokenize(query).Distinct().ToList();

        return _docs
            .Select(d =>
            {
                double score = 0;
                foreach (var term in terms)
                {
                    if (!d.Value.TermFreq.TryGetValue(term, out var tf)) continue;
                    var df = _docFreq[term];
                    var idf = Math.Log(1 + (n - df + 0.5) / (df + 0.5));
                    score += idf * tf * (k1 + 1) / (tf + k1 * (1 - b + b * d.Value.Length / avgLength));
                }
                return (Id: d.Key, Score: score);
            })
            .Where(x => x.Score > 0)
            .OrderByDescending(x => x.Score)
            .Take(topK)
            .ToList();
    }
}
