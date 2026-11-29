using EmbeddingsDemo;

var baseUrl = Environment.GetEnvironmentVariable("OLLAMA_URL") ?? "http://localhost:11434";
var model = Environment.GetEnvironmentVariable("EMBED_MODEL") ?? "nomic-embed-text";

using var http = new HttpClient { BaseAddress = new Uri(baseUrl), Timeout = TimeSpan.FromMinutes(2) };
var embedder = new OllamaEmbeddingClient(http, model);

// ---------------------------------------------------------------
// Demo 1: what an embedding looks like
// ---------------------------------------------------------------
Console.WriteLine("=== Demo 1: anatomy of an embedding ===");
var vector = await embedder.EmbedAsync("The cat sat on the mat.");
Console.WriteLine($"Dimensions: {vector.Length}");
Console.WriteLine($"First 8 values: [{string.Join(", ", vector.Take(8).Select(v => v.ToString("F4")))} ...]");
Console.WriteLine($"Magnitude: {VectorMath.Magnitude(vector):F4}");

// ---------------------------------------------------------------
// Demo 2: similarity matrix — meaning, not keywords
// ---------------------------------------------------------------
Console.WriteLine("\n=== Demo 2: similarity matrix ===");
string[] sentences =
[
    "How do I get my money back?",            // 0
    "What is your refund policy?",            // 1
    "When will my parcel arrive?",            // 2
    "How long does delivery take?",           // 3
    "The bank is on the river bank.",         // 4
];

var vectors = await embedder.EmbedAsync(sentences);
Console.Write("      ");
for (var j = 0; j < sentences.Length; j++) Console.Write($"  [{j}] ");
Console.WriteLine();
for (var i = 0; i < sentences.Length; i++)
{
    Console.Write($"[{i}]  ");
    for (var j = 0; j < sentences.Length; j++)
        Console.Write($" {VectorMath.CosineSimilarity(vectors[i], vectors[j]):F2} ");
    Console.WriteLine($"  {sentences[i]}");
}
Console.WriteLine("Notice: [0] and [1] share no keywords yet score high. So do [2] and [3].");

// ---------------------------------------------------------------
// Demo 3: semantic search over a handful of sentences
// ---------------------------------------------------------------
Console.WriteLine("\n=== Demo 3: tiny semantic search ===");
string[] knowledge =
[
    "Refunds are issued within 30 days of delivery.",
    "Standard shipping takes 3 to 5 business days.",
    "Electronics have a 12-month warranty.",
    "Members earn one loyalty point per ₹100 spent.",
];
var docVectors = await embedder.EmbedDocumentsAsync(knowledge);

const string query = "Can I return something I bought three weeks ago?";
var queryVector = await embedder.EmbedQueryAsync(query);

Console.WriteLine($"Query: {query}");
foreach (var (text, score) in knowledge
             .Select((t, i) => (t, VectorMath.CosineSimilarity(queryVector, docVectors[i])))
             .OrderByDescending(x => x.Item2))
{
    Console.WriteLine($"  {score:F3}  {text}");
}

// ---------------------------------------------------------------
// Demo 4: why the nomic task prefixes matter
// ---------------------------------------------------------------
Console.WriteLine("\n=== Demo 4: with vs without task prefixes ===");
var rawDocs = await embedder.EmbedAsync(knowledge);
var rawQuery = await embedder.EmbedAsync(query);
Console.WriteLine($"Score for the refund sentence without prefixes: {VectorMath.CosineSimilarity(rawQuery, rawDocs[0]):F3}");
Console.WriteLine($"Score for the refund sentence with prefixes:    {VectorMath.CosineSimilarity(queryVector, docVectors[0]):F3}");

// ---------------------------------------------------------------
// Demo 5: normalisation makes cosine == dot product
// ---------------------------------------------------------------
Console.WriteLine("\n=== Demo 5: normalisation ===");
var a = VectorMath.Normalize(vectors[0]);
var b = VectorMath.Normalize(vectors[1]);
Console.WriteLine($"Cosine(a, b): {VectorMath.CosineSimilarity(a, b):F6}");
Console.WriteLine($"Dot(a, b):    {VectorMath.Dot(a, b):F6}  (identical for unit vectors)");
