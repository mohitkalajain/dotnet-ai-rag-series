using Chunking;

var dataDir = Environment.GetEnvironmentVariable("DATA_DIR") ?? FindSampleData();
var file = args.Length > 0 ? args[0] : Path.Combine(dataDir, "refund-policy.md");
var text = File.ReadAllText(file).Replace("\r\n", "\n");

Console.WriteLine($"Document: {Path.GetFileName(file)} — {text.Length} chars, ~{text.Length / 4} tokens\n");

ITextChunker[] chunkers =
[
    new FixedSizeChunker(chunkSize: 300, overlap: 60),
    new SentenceChunker(maxChars: 300, overlapSentences: 1),
    new RecursiveChunker(maxChars: 300),
    new MarkdownChunker(maxChars: 600),
];

foreach (var chunker in chunkers)
{
    var chunks = chunker.Chunk(text);
    Console.WriteLine(new string('=', 90));
    Console.WriteLine($"{chunker.Name}: {chunks.Count} chunks, " +
                      $"avg {chunks.Average(c => c.Text.Length):F0} chars, " +
                      $"min {chunks.Min(c => c.Text.Length)}, max {chunks.Max(c => c.Text.Length)}");
    Console.WriteLine(new string('=', 90));

    foreach (var chunk in chunks)
    {
        var display = chunk.Text.Replace("\n", " ⏎ ");
        Console.WriteLine($"[{chunk.Index}] (~{chunk.EstimatedTokens} tok) {display}");
        Console.WriteLine();
    }
}

static string FindSampleData()
{
    var dir = new DirectoryInfo(AppContext.BaseDirectory);
    while (dir is not null && !Directory.Exists(Path.Combine(dir.FullName, "sample-data"))) dir = dir.Parent;
    return dir is null ? "sample-data" : Path.Combine(dir.FullName, "sample-data");
}
