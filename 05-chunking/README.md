# Part 05 — Chunking: Preparing Documents for Retrieval

> **Series:** AI, RAG & Vector Databases with .NET · **Previous:** [Part 04](../04-pgvector/README.md) · **Next:** [Part 06 — Basic RAG](../06-basic-rag/README.md)

So far we have split documents on blank lines and hoped for the best. That works for our tidy sample files and fails on everything real: 80-page PDFs, wiki pages with giant tables, support tickets with no paragraphs at all. **Chunking** — how you cut documents into retrievable pieces — has more influence on RAG quality than the choice of LLM or vector database. This article builds four chunkers and explains when to use each.

## What you will learn

- Why we chunk at all, and the precision-vs-context trade-off
- Fixed-size, sentence, recursive and structure-aware (Markdown) chunking
- Overlap: what it buys and what it costs
- Contextual headers: making chunks understandable out of context
- Practical defaults and how to choose

## 1. Why chunk?

Three reasons:

1. **Embedding models truncate.** Most accept a few hundred to a few thousand tokens. Text beyond the limit is silently ignored.
2. **One vector per topic.** An embedding is an *average* of the meaning of its input. A chunk about refunds, shipping *and* warranty produces a blurry vector that matches none of those questions well.
3. **The context window is a budget.** In RAG we paste the top-K chunks into the prompt. Smaller, focused chunks let us include more distinct facts for the same token cost.

But chunks that are too small lose the context needed to make sense of them. "It takes 5–7 business days" is useless if the chunk does not say *what* takes 5–7 days.

```
too small  ◄────────────── sweet spot ──────────────►  too big
precise but context-free     focused + self-contained     context-rich but blurry
```

## 2. Strategy 1 — fixed-size windows

Cut every *N* characters (or tokens), sliding back by an overlap so content at a boundary appears in both neighbours.

```csharp
var end = Math.Min(start + chunkSize, text.Length);
var lastSpace = text.LastIndexOf(' ', end - 1, end - start);
if (lastSpace > start) end = lastSpace;      // don't cut words
chunks.Add(text[start..end].Trim());
start = end - overlap;                        // then snap to a word boundary
```

**Pros:** trivial, predictable chunk sizes, works on any text.
**Cons:** ignores structure. Run the demo and you will see chunks ending with a dangling `##` and starting mid-sentence.

Use it for unstructured text (transcripts, OCR output) or as the last-resort fallback inside other strategies.

## 3. Strategy 2 — sentence packing

Split into sentences, then greedily pack whole sentences until the size limit, carrying the last *N* sentences into the next chunk:

```csharp
foreach (var sentence in sentences)
{
    if (length + sentence.Length > maxChars && current.Count > 0)
    {
        chunks.Add(string.Join(" ", current));
        current = current.TakeLast(overlapSentences).ToList();   // sentence-level overlap
        length = current.Sum(s => s.Length + 1);
    }
    current.Add(sentence);
    length += sentence.Length + 1;
}
```

**Pros:** never breaks a sentence; overlap is meaningful.
**Cons:** still blind to sections — a chunk can straddle two unrelated headings. Sentence detection with a regex is imperfect ("e.g.", "Rs. 500", decimals); for production, consider a proper tokenizer.

## 4. Strategy 3 — recursive splitting

This is the default in many RAG frameworks. Try the coarsest separator first; only pieces that are still too large get split with the next, finer separator. Small neighbours are merged back up to the limit.

```csharp
private readonly string[] _separators = ["\n## ", "\n\n", "\n", ". ", " "];

private IEnumerable<string> Split(string text, int level)
{
    if (text.Length <= maxChars || level >= _separators.Length) { yield return text; yield break; }

    foreach (var part in SplitKeepingSeparator(text, _separators[level]))
    {
        if (part.Length > maxChars)
            foreach (var sub in Split(part, level + 1)) yield return sub;   // recurse finer
        else
            /* merge into buffer up to maxChars */;
    }
}
```

**Pros:** respects natural boundaries whenever possible, degrades gracefully, format-agnostic.
**Cons:** chunks still lose their heading context once separated.

## 5. Strategy 4 — structure-aware (Markdown) chunking with contextual headers

Our documents have headings. Use them: one chunk per section, and **prepend the heading path** to every chunk.

```
Northwind Store — Refund Policy > Refund timelines
Approved refunds are returned to the original payment method. Card refunds take 5–7 business days. ...
```

Now the chunk is self-explanatory: "5–7 business days" is clearly about *refund* timelines at *Northwind*. The heading path also becomes great citation metadata. Sections larger than the limit are split with the sentence chunker, and every piece still gets the header.

This idea generalises: for any format, add whatever context makes the chunk stand alone — document title, section, product name, date. Some teams go further and ask an LLM to write a one-sentence summary of the surrounding document to prepend to each chunk ("contextual retrieval"). It improves retrieval noticeably at the cost of one LLM call per chunk during ingestion.

## 6. Run the comparison

```bash
cd 05-chunking/src/Chunking
dotnet run                                   # chunks sample-data/refund-policy.md
dotnet run -- ../../../sample-data/shipping.md
```

No Ollama needed. Compare the outputs:

| Strategy | Chunks | Observation |
|----------|--------|-------------|
| Fixed size | 4 | Dangling headings, chunks start mid-sentence |
| Sentence packing | 5 | Clean sentences, but sections bleed into each other |
| Recursive | 4 | One section per chunk — headings stay attached |
| Markdown + headers | 4 | One section per chunk **and** each carries its full context |

## 7. Overlap: how much?

Overlap protects facts that straddle a boundary. It also duplicates storage and can return near-identical chunks in the same top-K. Guidelines:

- **Fixed-size:** 10–20% of the chunk size.
- **Sentence:** 1–2 sentences.
- **Structure-aware:** often zero — sections are natural units, and the heading prefix already carries the context.

## 8. Practical defaults

| Content | Strategy | Size |
|---------|----------|------|
| Markdown / HTML docs, wikis | Structure-aware + heading path | 300–800 tokens |
| PDFs (converted to text) | Recursive | 400–600 tokens, 10–15% overlap |
| Chat logs, tickets, transcripts | Sentence or per-message | 200–400 tokens |
| Code | Split by class/method (syntax-aware) | 1 member per chunk |
| FAQs | One Q&A pair per chunk | as-is |

Then **measure** (Part 09). Chunk size is a hyper-parameter; the right value is whatever retrieves the right chunk for your real questions.

## 9. Don't forget the cleanup

Before chunking: strip HTML/boilerplate, normalise whitespace and line endings (`\r\n` → `\n`), remove page headers/footers repeated on every PDF page, and keep tables together where possible (a half table is worse than none).

## Key takeaways

- Chunking quality drives retrieval quality more than any other single choice.
- Prefer boundaries that already exist in the document: sections > paragraphs > sentences > characters.
- Make each chunk stand alone by prepending its heading path or document title.
- Use modest overlap for unstructured text; little or none for structure-aware chunks.
- Treat chunk size as a parameter to tune with evaluation, not a constant.

---

**Next:** [Part 06 — Your First RAG Pipeline →](../06-basic-rag/README.md)
