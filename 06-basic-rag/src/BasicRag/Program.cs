using BasicRag;

const int Dimensions = 768;
var ollamaUrl = Environment.GetEnvironmentVariable("OLLAMA_URL") ?? "http://localhost:11434";
var chatModel = Environment.GetEnvironmentVariable("CHAT_MODEL") ?? "llama3.2";
var embedModel = Environment.GetEnvironmentVariable("EMBED_MODEL") ?? "nomic-embed-text";
var dataDir = Environment.GetEnvironmentVariable("DATA_DIR") ?? FindSampleData();

using var http = new HttpClient { BaseAddress = new Uri(ollamaUrl), Timeout = TimeSpan.FromMinutes(5) };

var pipeline = new RagPipeline(
    embedder: new OllamaEmbeddingClient(http, embedModel),
    chat: new OllamaChatClient(http, chatModel),
    store: new InMemoryVectorStore(Dimensions),
    chunker: new MarkdownChunker(maxChars: 800),
    options: new RagOptions(TopK: 4, MinScore: 0.45f));

// ---------------------------------------------------------------
// Ingest every Markdown file in sample-data/
// ---------------------------------------------------------------
Console.WriteLine($"Ingesting documents from {dataDir}");
foreach (var file in Directory.GetFiles(dataDir, "*.md"))
{
    var count = await pipeline.IngestAsync(Path.GetFileName(file), await File.ReadAllTextAsync(file));
    Console.WriteLine($"  {Path.GetFileName(file),-22} → {count} chunks");
}

// ---------------------------------------------------------------
// Demo questions, including one the documents cannot answer
// ---------------------------------------------------------------
string[] demo =
[
    "What is the refund window for perishable goods?",   // the question Part 01's LLM got wrong
    "I paid by UPI. When will I get my refund?",
    "Do I lose my loyalty points if I return an order?",
    "Does Northwind sell gaming laptops?",               // not in the documents → should say "I don't know"
];

foreach (var q in demo) await AskAndPrint(q);

// ---------------------------------------------------------------
// Interactive mode
// ---------------------------------------------------------------
Console.WriteLine("\nYour turn — ask anything about Northwind (empty line to quit).");
while (Console.ReadLine() is { Length: > 0 } question)
{
    await AskAndPrint(question);
    Console.WriteLine();
}

async Task AskAndPrint(string question)
{
    Console.WriteLine($"\nQ: {question}");
    var answer = await pipeline.AskAsync(question);

    Console.Write("A: ");
    await foreach (var token in answer.AnswerStream) Console.Write(token);
    Console.WriteLine();

    foreach (var c in answer.Citations)
        Console.WriteLine($"   [{c.Number}] {c.Source}{(c.Heading is null ? "" : $" — {c.Heading}")} (score {c.Score:F2})");
}

static string FindSampleData()
{
    var dir = new DirectoryInfo(AppContext.BaseDirectory);
    while (dir is not null && !Directory.Exists(Path.Combine(dir.FullName, "sample-data"))) dir = dir.Parent;
    return dir is null ? "sample-data" : Path.Combine(dir.FullName, "sample-data");
}
