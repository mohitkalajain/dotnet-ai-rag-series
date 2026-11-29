using System.Text.Json;
using RagEvaluation;

var ollamaUrl = Environment.GetEnvironmentVariable("OLLAMA_URL") ?? "http://localhost:11434";
var chatModel = Environment.GetEnvironmentVariable("CHAT_MODEL") ?? "llama3.2";
var embedModel = Environment.GetEnvironmentVariable("EMBED_MODEL") ?? "nomic-embed-text";
var dataDir = Environment.GetEnvironmentVariable("DATA_DIR") ?? FindSampleData();
var runJudge = args.Contains("--judge");

using var http = new HttpClient { BaseAddress = new Uri(ollamaUrl), Timeout = TimeSpan.FromMinutes(5) };
var embedder = new OllamaEmbeddingClient(http, embedModel);
var evaluator = new Evaluator(embedder);

var golden = JsonSerializer.Deserialize<List<GoldenItem>>(
    File.ReadAllText(Path.Combine(AppContext.BaseDirectory, "golden-set.json")),
    new JsonSerializerOptions(JsonSerializerDefaults.Web))!;
Console.WriteLine($"Golden set: {golden.Count} questions\n");

// ---------------------------------------------------------------
// Compare chunking strategies × K — the experiment Part 05 promised
// ---------------------------------------------------------------
(string Name, ITextChunker Chunker)[] configs =
[
    ("Fixed 200/40", new FixedSizeChunker(200, 40)),
    ("Fixed 500/100", new FixedSizeChunker(500, 100)),
    ("Sentence 400", new SentenceChunker(400, 1)),
    ("Recursive 400", new RecursiveChunker(400)),
    ("Markdown 800", new MarkdownChunker(800)),
];

var reports = new List<RetrievalReport>();
var indexes = new Dictionary<string, InMemoryVectorStore>();
foreach (var (name, chunker) in configs)
{
    var (store, chunks) = await evaluator.BuildIndexAsync(chunker, dataDir);
    indexes[name] = store;
    foreach (var k in new[] { 1, 3, 5 })
        reports.Add(await evaluator.EvaluateRetrievalAsync(name, store, chunks, golden, k));
}

Console.WriteLine($"{"Config",-16} {"Chunks",6} {"K",3} {"Hit@K",7} {"MRR",6} {"ms/q",7}");
Console.WriteLine(new string('-', 52));
foreach (var r in reports)
    Console.WriteLine($"{r.Name,-16} {r.Chunks,6} {r.K,3} {r.HitRate,7:P0} {r.Mrr,6:F2} {r.AvgLatencyMs,7:F0}");

var best = reports.Where(r => r.K == 3).OrderByDescending(r => r.Mrr).First();
Console.WriteLine($"\nBest at K=3: {best.Name} (MRR {best.Mrr:F2})");
if (best.Misses.Count > 0)
{
    Console.WriteLine("Still missed:");
    foreach (var m in best.Misses) Console.WriteLine($"  - {m}");
}

// ---------------------------------------------------------------
// Optional: answer quality with an LLM judge (slow)
// ---------------------------------------------------------------
if (runJudge)
{
    Console.WriteLine($"\nLLM-as-judge on '{best.Name}', K=3 ...");
    var chat = new OllamaChatClient(http, chatModel);
    var judge = await Evaluator.EvaluateAnswersAsync(chat, embedder, indexes[best.Name], golden, k: 3);
    Console.WriteLine($"\nFaithfulness: {judge.Faithfulness:P0}   Answer relevance: {judge.Relevance:P0}");
}
else
{
    Console.WriteLine("\nRun with --judge to also score generated answers (faithfulness / relevance).");
}

static string FindSampleData()
{
    var dir = new DirectoryInfo(AppContext.BaseDirectory);
    while (dir is not null && !Directory.Exists(Path.Combine(dir.FullName, "sample-data"))) dir = dir.Parent;
    return dir is null ? "sample-data" : Path.Combine(dir.FullName, "sample-data");
}
