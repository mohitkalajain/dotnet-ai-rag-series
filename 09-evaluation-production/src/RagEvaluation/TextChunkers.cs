using System.Text;
using System.Text.RegularExpressions;

namespace RagEvaluation;

/// <summary>A piece of a document, ready to embed.</summary>
/// <param name="Text">Text that will be embedded and shown to the LLM.</param>
/// <param name="Index">Position of the chunk within its document.</param>
/// <param name="Heading">Section heading the chunk belongs to (if known) — useful for citations.</param>
public sealed record TextChunk(string Text, int Index, string? Heading = null)
{
    /// <summary>Rough token estimate (~4 characters per token for English).</summary>
    public int EstimatedTokens => (Text.Length + 3) / 4;
}

public interface ITextChunker
{
    string Name { get; }
    IReadOnlyList<TextChunk> Chunk(string text);
}

/// <summary>
/// Strategy 1 — fixed-size windows with overlap. Simple and predictable, but happily cuts
/// sentences (and words, here we at least snap to whitespace) in half.
/// </summary>
public sealed class FixedSizeChunker(int chunkSize = 400, int overlap = 80) : ITextChunker
{
    public string Name => $"Fixed size ({chunkSize} chars, {overlap} overlap)";

    public IReadOnlyList<TextChunk> Chunk(string text)
    {
        if (overlap >= chunkSize) throw new ArgumentException("Overlap must be smaller than chunk size.");
        var chunks = new List<TextChunk>();
        var start = 0;
        while (start < text.Length)
        {
            var end = Math.Min(start + chunkSize, text.Length);
            if (end < text.Length)
            {
                var lastSpace = text.LastIndexOf(' ', end - 1, end - start);
                if (lastSpace > start) end = lastSpace;
            }

            var piece = text[start..end].Trim();
            if (piece.Length > 0) chunks.Add(new TextChunk(piece, chunks.Count));
            if (end >= text.Length) break;

            var next = end - overlap;
            if (next <= start) next = end; // always make progress
            // snap the overlap start forward to a word boundary
            var space = text.IndexOf(' ', next);
            start = space >= 0 && space < end ? space + 1 : next;
        }
        return chunks;
    }
}

/// <summary>
/// Strategy 2 — pack whole sentences into chunks up to a size limit, carrying the last
/// N sentences into the next chunk as overlap. Never splits a sentence.
/// </summary>
public sealed partial class SentenceChunker(int maxChars = 500, int overlapSentences = 1) : ITextChunker
{
    public string Name => $"Sentence packing ({maxChars} chars, {overlapSentences} sentence overlap)";

    [GeneratedRegex(@"(?<=[.!?])\s+(?=[A-Z0-9#""'(])")]
    private static partial Regex SentenceBoundary();

    public static IReadOnlyList<string> SplitSentences(string text) =>
        SentenceBoundary().Split(Regex.Replace(text, @"\s+", " ").Trim())
            .Where(s => s.Length > 0).ToList();

    public IReadOnlyList<TextChunk> Chunk(string text)
    {
        var sentences = SplitSentences(text);
        var chunks = new List<TextChunk>();
        var current = new List<string>();
        var length = 0;

        foreach (var sentence in sentences)
        {
            if (length + sentence.Length > maxChars && current.Count > 0)
            {
                chunks.Add(new TextChunk(string.Join(" ", current), chunks.Count));
                current = current.TakeLast(overlapSentences).ToList();
                length = current.Sum(s => s.Length + 1);
            }
            current.Add(sentence);
            length += sentence.Length + 1;
        }
        if (current.Count > 0) chunks.Add(new TextChunk(string.Join(" ", current), chunks.Count));
        return chunks;
    }
}

/// <summary>
/// Strategy 3 — recursive splitting. Try the "biggest" natural boundary first (sections,
/// paragraphs, lines, sentences, words) and only fall back to a smaller one when a piece is
/// still too large. Small neighbours are merged back together up to the size limit.
/// </summary>
public sealed class RecursiveChunker(int maxChars = 500, string[]? separators = null) : ITextChunker
{
    private readonly string[] _separators = separators ?? ["\n## ", "\n\n", "\n", ". ", " "];

    public string Name => $"Recursive ({maxChars} chars)";

    public IReadOnlyList<TextChunk> Chunk(string text) =>
        Split(text, 0).Select(t => t.Trim()).Where(t => t.Length > 0)
            .Select((t, i) => new TextChunk(t, i)).ToList();

    private IEnumerable<string> Split(string text, int level)
    {
        if (text.Length <= maxChars || level >= _separators.Length)
        {
            yield return text;
            yield break;
        }

        var separator = _separators[level];
        var buffer = new StringBuilder();

        foreach (var part in SplitKeepingSeparator(text, separator))
        {
            // Piece still too big? Flush what we have and recurse with a finer separator.
            if (part.Length > maxChars)
            {
                if (buffer.Length > 0) { yield return buffer.ToString(); buffer.Clear(); }
                foreach (var sub in Split(part, level + 1)) yield return sub;
                continue;
            }

            // Merge small neighbours until adding the next one would exceed the limit.
            if (buffer.Length + part.Length > maxChars)
            {
                yield return buffer.ToString();
                buffer.Clear();
            }
            buffer.Append(part);
        }
        if (buffer.Length > 0) yield return buffer.ToString();
    }

    /// <summary>
    /// Splits text on a separator but keeps the separator in the output, so headings
    /// ("\n## ") stay at the start of their section and full stops stay on their sentence.
    /// </summary>
    private static IEnumerable<string> SplitKeepingSeparator(string text, string separator)
    {
        // "\n## " is a prefix of the NEXT piece; "\n\n", "\n", ". ", " " end the PREVIOUS piece.
        var isPrefix = separator.StartsWith('\n') && separator.Trim().Length > 0;
        var start = 0;
        var searchFrom = 0;
        while (true)
        {
            var index = text.IndexOf(separator, searchFrom, StringComparison.Ordinal);
            if (index < 0)
            {
                if (start < text.Length) yield return text[start..];
                yield break;
            }

            var cut = isPrefix ? index : index + separator.Length;
            if (cut > start) yield return text[start..cut];
            start = cut;
            searchFrom = isPrefix ? index + 1 : cut;
        }
    }
}

/// <summary>
/// Strategy 4 — structure-aware Markdown chunking. Splits on headings, keeps the heading
/// path ("Refund Policy > Refund timelines") and prepends it to every chunk so the
/// chunk still makes sense out of context. Oversized sections are split by sentences.
/// </summary>
public sealed class MarkdownChunker(int maxChars = 800) : ITextChunker
{
    public string Name => $"Markdown sections ({maxChars} chars)";

    public IReadOnlyList<TextChunk> Chunk(string text)
    {
        var chunks = new List<TextChunk>();
        var headings = new string?[7];
        var body = new StringBuilder();

        void Flush()
        {
            var content = body.ToString().Trim();
            body.Clear();
            if (content.Length == 0) return;

            var path = string.Join(" > ", headings.Where(h => h is not null));
            var pieces = content.Length <= maxChars
                ? [content]
                : new SentenceChunker(maxChars, 1).Chunk(content).Select(c => c.Text).ToArray();

            foreach (var piece in pieces)
            {
                var withContext = string.IsNullOrEmpty(path) ? piece : $"{path}\n{piece}";
                chunks.Add(new TextChunk(withContext, chunks.Count, path));
            }
        }

        foreach (var line in text.Split('\n'))
        {
            var match = Regex.Match(line, @"^(#{1,6})\s+(.*)$");
            if (match.Success)
            {
                Flush();
                var level = match.Groups[1].Value.Length;
                headings[level] = match.Groups[2].Value.Trim();
                for (var i = level + 1; i < headings.Length; i++) headings[i] = null;
            }
            else
            {
                body.AppendLine(line);
            }
        }
        Flush();
        return chunks;
    }
}
