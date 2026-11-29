using System.Text;
using System.Text.RegularExpressions;
using KnowledgeRag.Application.Abstractions;
using KnowledgeRag.Application.Common;
using Microsoft.Extensions.Options;

namespace KnowledgeRag.Infrastructure.Chunking;

/// <summary>
/// Structure-aware chunker from Part 05: one chunk per Markdown section, with the heading
/// path prepended so every chunk is understandable on its own. Oversized sections are
/// packed by sentences with a one-sentence overlap. Plain text without headings falls
/// back to sentence packing automatically.
/// </summary>
public sealed partial class MarkdownChunker(IOptions<RagOptions> options) : ITextChunker
{
    private readonly int _maxChars = options.Value.ChunkMaxChars;

    [GeneratedRegex(@"^(#{1,6})\s+(.*)$")]
    private static partial Regex HeadingLine();

    [GeneratedRegex(@"(?<=[.!?])\s+(?=[A-Z0-9#""'(])")]
    private static partial Regex SentenceBoundary();

    [GeneratedRegex(@"\s+")]
    private static partial Regex Whitespace();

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
            foreach (var piece in content.Length <= _maxChars ? new[] { content } : PackSentences(content))
            {
                var withContext = path.Length == 0 ? piece : $"{path}\n{piece}";
                chunks.Add(new TextChunk(withContext, chunks.Count, path.Length == 0 ? null : path));
            }
        }

        foreach (var line in text.Replace("\r\n", "\n").Split('\n'))
        {
            var match = HeadingLine().Match(line);
            if (!match.Success)
            {
                body.AppendLine(line);
                continue;
            }

            Flush();
            var level = match.Groups[1].Value.Length;
            headings[level] = match.Groups[2].Value.Trim();
            for (var i = level + 1; i < headings.Length; i++) headings[i] = null;
        }
        Flush();
        return chunks;
    }

    private IEnumerable<string> PackSentences(string text)
    {
        var sentences = SentenceBoundary().Split(Whitespace().Replace(text, " ").Trim());
        var current = new List<string>();
        var length = 0;

        foreach (var sentence in sentences)
        {
            if (length + sentence.Length > _maxChars && current.Count > 0)
            {
                yield return string.Join(' ', current);
                current = [current[^1]]; // one-sentence overlap
                length = current[0].Length + 1;
            }
            current.Add(sentence);
            length += sentence.Length + 1;
        }
        if (current.Count > 0) yield return string.Join(' ', current);
    }
}
