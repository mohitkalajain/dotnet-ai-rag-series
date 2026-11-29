using System.Diagnostics;
using VectorSearch;

const int Dimensions = 768;
var baseUrl = Environment.GetEnvironmentVariable("OLLAMA_URL") ?? "http://localhost:11434";
var model = Environment.GetEnvironmentVariable("EMBED_MODEL") ?? "nomic-embed-text";
var dataDir = Environment.GetEnvironmentVariable("DATA_DIR") ?? FindSampleData();
const string IndexFile = "vector-index.json";

if (args.Contains("--benchmark"))
{
    RunBenchmark();
    return;
}

using var http = new HttpClient { BaseAddress = new Uri(baseUrl), Timeout = TimeSpan.FromMinutes(2) };
var embedder = new OllamaEmbeddingClient(http, model);

// ---------------------------------------------------------------
// Build (or load) the index
// ---------------------------------------------------------------
InMemoryVectorStore store;
if (File.Exists(IndexFile))
{
    store = await InMemoryVectorStore.LoadAsync(IndexFile, Dimensions);
    Console.WriteLine($"Loaded {store.Count} vectors from {IndexFile}");
}
else
{
    store = new InMemoryVectorStore(Dimensions);
    foreach (var file in Directory.GetFiles(dataDir, "*.md"))
    {
        // Naive split: one record per paragraph. Part 05 does this properly.
        var paragraphs = File.ReadAllText(file)
            .Split("\n\n", StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries)
            .Where(p => !p.StartsWith("# ")) // skip document titles
            .ToList();

        var vectors = await embedder.EmbedDocumentsAsync(paragraphs);
        for (var i = 0; i < paragraphs.Count; i++)
        {
            store.Upsert(new VectorRecord(
                Id: $"{Path.GetFileNameWithoutExtension(file)}#{i}",
                Text: paragraphs[i],
                Vector: vectors[i],
                Metadata: new() { ["source"] = Path.GetFileName(file) }));
        }
        Console.WriteLine($"Indexed {paragraphs.Count,3} paragraphs from {Path.GetFileName(file)}");
    }
    await store.SaveAsync(IndexFile);
    Console.WriteLine($"Saved index to {IndexFile} (delete it to rebuild)");
}

// ---------------------------------------------------------------
// Interactive search
// ---------------------------------------------------------------
Console.WriteLine("\nAsk a question (prefix with 'shipping:' to filter by source, empty line to quit).");
while (true)
{
    Console.Write("\n> ");
    var input = Console.ReadLine();
    if (string.IsNullOrWhiteSpace(input)) break;

    Func<VectorRecord, bool>? filter = null;
    if (input.Contains(':'))
    {
        var parts = input.Split(':', 2);
        var source = parts[0].Trim();
        filter = r => r.Metadata["source"].StartsWith(source, StringComparison.OrdinalIgnoreCase);
        input = parts[1];
    }

    var sw = Stopwatch.StartNew();
    var queryVector = await embedder.EmbedQueryAsync(input);
    var embedMs = sw.ElapsedMilliseconds;
    sw.Restart();
    var results = store.Search(queryVector, topK: 3, filter);
    var searchMs = sw.Elapsed.TotalMilliseconds;

    foreach (var r in results)
    {
        var preview = r.Record.Text.Replace('\n', ' ');
        if (preview.Length > 110) preview = preview[..110] + "…";
        Console.WriteLine($"  {r.Score:F3}  [{r.Record.Metadata["source"]}] {preview}");
    }
    Console.WriteLine($"  (embedding {embedMs} ms, search {searchMs:F2} ms)");
}

// ---------------------------------------------------------------
// Benchmark: how brute force scales (no Ollama needed)
// ---------------------------------------------------------------
static void RunBenchmark()
{
    var rng = new Random(42);
    float[] RandomVector() => Enumerable.Range(0, Dimensions).Select(_ => (float)rng.NextDouble() - 0.5f).ToArray();

    foreach (var n in new[] { 1_000, 10_000, 100_000 })
    {
        var store = new InMemoryVectorStore(Dimensions);
        for (var i = 0; i < n; i++)
            store.Upsert(new VectorRecord(i.ToString(), "", RandomVector(), new()));

        var query = RandomVector();
        store.Search(query); // warm-up
        var sw = Stopwatch.StartNew();
        const int runs = 20;
        for (var i = 0; i < runs; i++) store.Search(query, topK: 5);
        Console.WriteLine($"{n,8:N0} vectors → {sw.Elapsed.TotalMilliseconds / runs,8:F2} ms per query");
    }
    Console.WriteLine("Latency grows linearly with n. At millions of vectors you need an ANN index (Part 04).");
}

static string FindSampleData()
{
    var dir = new DirectoryInfo(AppContext.BaseDirectory);
    while (dir is not null && !Directory.Exists(Path.Combine(dir.FullName, "sample-data"))) dir = dir.Parent;
    return dir is null ? "sample-data" : Path.Combine(dir.FullName, "sample-data");
}
