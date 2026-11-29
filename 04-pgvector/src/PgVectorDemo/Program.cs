using Npgsql;
using PgVectorDemo;

var connectionString = Environment.GetEnvironmentVariable("PG_CONNECTION")
                       ?? "Host=localhost;Port=5432;Database=ragdb;Username=rag;Password=rag";
var ollamaUrl = Environment.GetEnvironmentVariable("OLLAMA_URL") ?? "http://localhost:11434";
var model = Environment.GetEnvironmentVariable("EMBED_MODEL") ?? "nomic-embed-text";
var dataDir = Environment.GetEnvironmentVariable("DATA_DIR") ?? FindSampleData();

// UseVector() registers the pgvector type mapping with Npgsql.
var dataSourceBuilder = new NpgsqlDataSourceBuilder(connectionString);
dataSourceBuilder.UseVector();
await using var dataSource = dataSourceBuilder.Build();

using var http = new HttpClient { BaseAddress = new Uri(ollamaUrl), Timeout = TimeSpan.FromMinutes(2) };
var embedder = new OllamaEmbeddingClient(http, model);
var repository = new ChunkRepository(dataSource, model);

// ---------------------------------------------------------------
// 1. Schema
// ---------------------------------------------------------------
await repository.EnsureSchemaAsync();
Console.WriteLine("Schema ready (extension, table, HNSW index).");

// ---------------------------------------------------------------
// 2. Ingest the sample documents (idempotent thanks to UPSERT)
// ---------------------------------------------------------------
foreach (var file in Directory.GetFiles(dataDir, "*.md"))
{
    var paragraphs = File.ReadAllText(file)
        .Split("\n\n", StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries)
        .Where(p => !p.StartsWith("# "))
        .ToList();

    var vectors = await embedder.EmbedDocumentsAsync(paragraphs);
    await repository.UpsertAsync(Path.GetFileName(file), paragraphs, vectors);
    Console.WriteLine($"Upserted {paragraphs.Count,3} chunks from {Path.GetFileName(file)}");
}

// ---------------------------------------------------------------
// 3. Search
// ---------------------------------------------------------------
string[] questions =
[
    "How long do UPI refunds take?",
    "Is water damage covered?",
    "What do Gold members get?"
];

foreach (var question in questions)
{
    Console.WriteLine($"\nQ: {question}");
    var queryVector = await embedder.EmbedQueryAsync(question);
    foreach (var row in await repository.SearchAsync(queryVector, topK: 3))
    {
        var preview = row.Content.Replace('\n', ' ');
        if (preview.Length > 100) preview = preview[..100] + "…";
        Console.WriteLine($"  sim={row.Similarity:F3}  [{row.Source}] {preview}");
    }
}

// ---------------------------------------------------------------
// 4. Filtered search
// ---------------------------------------------------------------
Console.WriteLine("\nFiltered to shipping.md only:");
var q = await embedder.EmbedQueryAsync("How long will it take?");
foreach (var row in await repository.SearchAsync(q, topK: 2, sourceFilter: "shipping.md"))
    Console.WriteLine($"  sim={row.Similarity:F3}  {row.Content.Split('\n')[0]}");

// ---------------------------------------------------------------
// 5. Query plan
// ---------------------------------------------------------------
Console.WriteLine("\nEXPLAIN ANALYZE:");
Console.WriteLine(await repository.ExplainAsync(q));
Console.WriteLine("(With only a few rows Postgres may prefer a sequential scan — that is expected. See the article.)");

static string FindSampleData()
{
    var dir = new DirectoryInfo(AppContext.BaseDirectory);
    while (dir is not null && !Directory.Exists(Path.Combine(dir.FullName, "sample-data"))) dir = dir.Parent;
    return dir is null ? "sample-data" : Path.Combine(dir.FullName, "sample-data");
}
