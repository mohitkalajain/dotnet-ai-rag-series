using AdvancedRag;

const int Dimensions = 768;
var ollamaUrl = Environment.GetEnvironmentVariable("OLLAMA_URL") ?? "http://localhost:11434";
var chatModel = Environment.GetEnvironmentVariable("CHAT_MODEL") ?? "llama3.2";
var embedModel = Environment.GetEnvironmentVariable("EMBED_MODEL") ?? "nomic-embed-text";
var dataDir = Environment.GetEnvironmentVariable("DATA_DIR") ?? FindSampleData();

using var http = new HttpClient { BaseAddress = new Uri(ollamaUrl), Timeout = TimeSpan.FromMinutes(5) };
var embedder = new OllamaEmbeddingClient(http, embedModel);
var chat = new OllamaChatClient(http, chatModel);

var retriever = new HybridRetriever(embedder, new InMemoryVectorStore(Dimensions), new Bm25Index());
var transformer = new QueryTransformer(chat);
var reranker = new LlmReranker(chat);
var chunker = new MarkdownChunker(maxChars: 800);

foreach (var file in Directory.GetFiles(dataDir, "*.md"))
    await retriever.IndexAsync(Path.GetFileName(file), chunker.Chunk(File.ReadAllText(file).Replace("\r\n", "\n")));
Console.WriteLine("Indexed sample-data (vector + BM25).\n");

// ---------------------------------------------------------------
// Demo 1: vector vs keyword vs hybrid, side by side
// ---------------------------------------------------------------
string[] questions =
[
    "₹149 express",                            // exact price token ~ keyword-friendly
    "my parcel is stuck and not moving",       // paraphrase ~ vector-friendly
    "Does Platinum include early sale access?"
];

foreach (var q in questions)
{
    Console.WriteLine($"Q: {q}");
    Print("vector ", await retriever.VectorOnlyAsync(q, 3));
    Print("keyword", retriever.KeywordOnly(q, 3));
    Print("hybrid ", await retriever.HybridAsync(q, 3));
    Console.WriteLine();
}

// ---------------------------------------------------------------
// Demo 2: query rewriting for follow-up questions
// ---------------------------------------------------------------
Console.WriteLine("=== Conversational follow-up ===");
var history = new List<ChatMessage>
{
    ChatMessage.User("How long do UPI refunds take?"),
    ChatMessage.Assistant("UPI and wallet refunds usually arrive within 24 hours [1].")
};
const string followUp = "and for cards?";
var standalone = await transformer.RewriteAsStandaloneAsync(history, followUp);
Console.WriteLine($"Follow-up:  {followUp}");
Console.WriteLine($"Rewritten:  {standalone}");
Print("raw      ", await retriever.HybridAsync(followUp, 2));
Print("rewritten", await retriever.HybridAsync(standalone, 2));

// ---------------------------------------------------------------
// Demo 3: multi-query expansion + RRF
// ---------------------------------------------------------------
Console.WriteLine("\n=== Multi-query expansion ===");
const string vague = "can I send stuff back";
var variants = await transformer.ExpandAsync(vague);
foreach (var v in variants) Console.WriteLine($"  • {v}");
var lists = new List<List<Candidate>>();
foreach (var v in variants) lists.Add(await retriever.HybridAsync(v, 5));
Print("fused", retriever.Fuse(lists, 3));

// ---------------------------------------------------------------
// Demo 4: retrieve wide, re-rank narrow, then answer
// ---------------------------------------------------------------
Console.WriteLine("\n=== Re-ranking + final answer ===");
const string hard = "If I return an order, what happens to the points and how is a cash on delivery payment refunded?";
var wide = await retriever.HybridAsync(hard, topK: 8);
Print("before rerank", wide.Take(4).ToList());
var top = await reranker.RerankAsync(hard, wide, topK: 3);
Print("after rerank ", top);

Console.Write("\nAnswer: ");
await foreach (var token in chat.StreamAsync(
[
    ChatMessage.System("Answer ONLY from the numbered context. Cite passages like [1]. If the answer is missing, say \"I don't know based on the available documents.\""),
    ChatMessage.User(PromptBuilder.Build(hard, top))
], new ChatOptions(0.1)))
{
    Console.Write(token);
}
Console.WriteLine();

static void Print(string label, IReadOnlyList<Candidate> results)
{
    Console.WriteLine($"  {label}: " + string.Join("  |  ",
        results.Select(r => $"{r.Id} ({r.Score:F3})")));
}

static string FindSampleData()
{
    var dir = new DirectoryInfo(AppContext.BaseDirectory);
    while (dir is not null && !Directory.Exists(Path.Combine(dir.FullName, "sample-data"))) dir = dir.Parent;
    return dir is null ? "sample-data" : Path.Combine(dir.FullName, "sample-data");
}
