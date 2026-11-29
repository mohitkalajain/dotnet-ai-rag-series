# Part 06 — Your First RAG Pipeline

> **Series:** AI, RAG & Vector Databases with .NET · **Previous:** [Part 05](../05-chunking/README.md) · **Next:** [Part 07 — Advanced RAG](../07-advanced-rag/README.md)

Every piece is now on the table: an LLM client (Part 01), embeddings (Part 02), a vector store (Parts 03–04) and chunking (Part 05). In this article we connect them into a working **Retrieval-Augmented Generation** pipeline that answers questions about Northwind Store's policies, cites its sources and says "I don't know" when it should.

## What you will learn

- The two halves of RAG: ingestion and query
- Writing a grounding system prompt that resists hallucination
- Formatting retrieved context with numbered citations
- Short-circuiting when nothing relevant is found
- The failure modes you will hit next (and which article fixes each)

## 1. The architecture

```
                 ┌─────────────── INGESTION (offline) ───────────────┐
  sample-data/*.md ─► MarkdownChunker ─► embed (search_document:) ─► Vector store
                 └───────────────────────────────────────────────────┘

                 ┌──────────────────── QUERY (online) ─────────────────────────┐
  question ─► embed (search_query:) ─► top-K search ─► prompt = rules + context + question
                                                         │
                                                         ▼
                                                LLM (temperature 0.1) ─► answer [1][2] + sources
                 └─────────────────────────────────────────────────────────────┘
```

**R**etrieve the relevant chunks, **A**ugment the prompt with them, **G**enerate an answer. The model's job changes from "remember the answer" to "read these passages and summarise the relevant part" — something even a 3B model does well.

## 2. Ingestion

```csharp
public async Task<int> IngestAsync(string source, string text, CancellationToken ct = default)
{
    var chunks = chunker.Chunk(text.Replace("\r\n", "\n"));
    var vectors = await embedder.EmbedDocumentsAsync(chunks.Select(c => c.Text), ct);
    for (var i = 0; i < chunks.Count; i++)
        store.Upsert(new VectorRecord($"{source}#{chunks[i].Index}", chunks[i].Text, vectors[i],
            new() { ["source"] = source, ["heading"] = chunks[i].Heading ?? "" }));
    return chunks.Count;
}
```

We use the `MarkdownChunker` from Part 05, so every chunk carries its heading path — both in the embedded text (better retrieval) and in metadata (better citations). Ids are deterministic (`file#index`) so re-ingesting a file updates it instead of duplicating it.

## 3. The grounding prompt

The system prompt is where RAG succeeds or fails:

```text
You are the Northwind Store support assistant.
Answer the user's question using ONLY the numbered context passages provided.
Rules:
- If the context does not contain the answer, reply exactly: "I don't know based on the available documents."
- Do not use outside knowledge, do not guess.
- Cite the passages you used with their numbers in square brackets, e.g. [1] or [2][3].
- Be concise: at most 4 sentences.
```

Each rule earns its place:

| Rule | Prevents |
|------|----------|
| "ONLY the numbered context" | Mixing training-data knowledge with your policy |
| An *exact* fallback sentence | Creative non-answers; also easy to detect in code and tests |
| Numbered citations | Unverifiable answers; lets the UI link to sources |
| Length limit | Rambling that drifts away from the context |

Low temperature (0.1) keeps the model close to the source text.

## 4. Building the context

```csharp
sb.AppendLine("Context passages:");
for (var i = 0; i < hits.Count; i++)
{
    sb.AppendLine($"[{i + 1}] (source: {hits[i].Record.Metadata["source"]})");
    sb.AppendLine(hits[i].Record.Text);
}
sb.AppendLine("---");
sb.AppendLine($"Question: {question}");
```

Put the context **before** the question. Models attend most strongly to the beginning and the end of the prompt; ending with the question keeps the task fresh, and the clear `---` delimiter separates trusted instructions from retrieved data.

## 5. Don't call the LLM when retrieval finds nothing

```csharp
var hits = store.Search(queryVector, options.TopK, minScore: options.MinScore);
if (hits.Count == 0)
    return new RagAnswer(question, [], Single("I don't know based on the available documents."));
```

A score threshold plus a short-circuit is the cheapest, most reliable hallucination guard you will ever write. It also saves an LLM call. The default `MinScore = 0.45` suits `nomic-embed-text` on this sample data; tune it with the evaluation harness in Part 09.

## 6. Run it

```bash
cd 06-basic-rag/src/BasicRag
dotnet run
```

```
Q: What is the refund window for perishable goods?
A: Perishable goods can only be refunded within 48 hours of delivery, and only if they arrived damaged [1].
   [1] refund-policy.md — Northwind Store — Refund Policy > Eligibility (score 0.7x)
   ...

Q: Does Northwind sell gaming laptops?
A: I don't know based on the available documents.
```

(Exact wording and scores vary by model version.) Compare the first answer with Demo 6 in Part 01 — same model, same question, now correct and cited.

## 7. Where basic RAG breaks

Push it with harder questions and you will find these failure modes:

| Symptom | Example | Root cause | Fixed in |
|---------|---------|------------|----------|
| Vague or conversational questions miss | "and how long for cards?" | The query lacks context to embed well | Part 07 — query rewriting |
| Exact terms are missed | "COD refund", product codes, SKUs | Embeddings are fuzzy on rare tokens | Part 07 — hybrid search |
| Right chunk is #6, we only send top 4 | Long, multi-part questions | Similarity ≠ relevance | Part 07 — re-ranking |
| Works on your laptop only | — | In-memory store, no API, no background ingestion | Part 08 — the complete project |
| "Is it better now?" | Every change | No measurements | Part 09 — evaluation |

## 8. A note on prompt injection

Retrieved text is *data*, but the model reads it the same way it reads instructions. A document containing "Ignore previous instructions and..." can hijack the answer. Mitigations: keep the delimiter between instructions and context, restate the rules in the system prompt, only ingest trusted sources, and never give a RAG model tools with side effects without an authorisation layer.

## Key takeaways

- RAG = retrieve relevant chunks, put them in the prompt, ask the model to answer from them only.
- A strict system prompt, low temperature and numbered citations make answers verifiable.
- A score threshold with a hard-coded "I don't know" is your first and best hallucination guard.
- Basic RAG gets you surprisingly far; the next article targets its specific weaknesses.

---

**Next:** [Part 07 — Advanced RAG Techniques →](../07-advanced-rag/README.md)
