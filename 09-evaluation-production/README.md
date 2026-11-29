# Part 09 — Evaluating and Shipping RAG to Production

> **Series:** AI, RAG & Vector Databases with .NET · **Previous:** [Part 08](../08-complete-project/README.md) · [Back to the series index](../README.md)

Throughout this series we said "measure it" whenever a choice came up: chunk size, top-K, thresholds, hybrid search, re-ranking. This final article builds the measuring tool — a small evaluation harness — and closes with a checklist for taking the Part 08 API to production.

## What you will learn

- Why "it looks right" is not an evaluation strategy
- Building a golden dataset in an afternoon
- Retrieval metrics: Hit Rate@K and MRR
- Generation metrics with an LLM-as-judge: faithfulness and answer relevance
- Running experiments: comparing five chunking strategies
- A production checklist: performance, security, cost, observability and operations

## 1. Evaluate retrieval and generation separately

A RAG answer can be wrong for two very different reasons:

```
question ──► RETRIEVAL ──► chunks ──► GENERATION ──► answer
               ▲                         ▲
     "the right chunk was        "the right chunk was there,
      never retrieved"            but the model ignored or
                                   misread it"
```

If you only judge final answers, you cannot tell which half to fix. So we measure each half on its own.

## 2. The golden dataset

A golden dataset is a list of realistic questions with known answers. Ours, [`golden-set.json`](src/RagEvaluation/golden-set.json), has 14 entries:

```json
{ "question": "My package hasn't moved for a week, what should I do?",
  "source": "shipping.md",
  "mustContain": "7 days" }
```

- **`question`** is phrased the way a *user* would ask it — deliberately not copying the document's wording ("a week" vs "7 days", "blender" vs "kitchen appliances").
- **`source` + `mustContain`** define a correct retrieval: a chunk from that file that contains that fact. This criterion works for *any* chunking strategy, so we can compare strategies fairly.

Where to get questions for a real system: support tickets, search logs, FAQs, and subject-matter experts. Start with 30–50; quality beats quantity. Include questions the system *should not* answer.

## 3. Retrieval metrics

| Metric | Definition | Answers the question |
|--------|------------|----------------------|
| **Hit Rate@K** | Share of questions with at least one correct chunk in the top K | "Will the model see the answer at all?" |
| **MRR** (Mean Reciprocal Rank) | Average of `1 / rank` of the first correct chunk (0 if none) | "How high is the answer ranked?" |

MRR matters because ranking order affects both what fits in the prompt and how much attention the model gives it. A correct chunk at rank 1 scores 1.0; at rank 3, 0.33.

```csharp
var results = store.Search(await embedder.EmbedQueryAsync(item.Question), k);
var found = results.Any(r => IsCorrect(r.Record, item));
if (found)
{
    hits++;
    reciprocalRanks += 1.0 / rank;
}
```

## 4. Experiment: which chunker wins?

[`Program.cs`](src/RagEvaluation/Program.cs) indexes the sample data five times — once per chunking strategy from Part 05 — and evaluates each at K = 1, 3 and 5:

```bash
cd 09-evaluation-production/src/RagEvaluation
dotnet run
```

```
Config           Chunks   K   Hit@K    MRR    ms/q
----------------------------------------------------
Fixed 200/40        ...   1    ...
...
Markdown 800        ...   5    ...

Best at K=3: ...
Still missed:
  - ...
```

Your exact numbers depend on model versions. What to look for:

- **Small fixed chunks** often have decent Hit@5 but poor Hit@1: facts get split across boundaries, or the chunk lacks the words that tie it to the question.
- **Structure-aware chunks** usually rank the right section first because the heading path ("Shipping Guide > Delays") adds vocabulary the question shares.
- **The "still missed" list is the most valuable output.** Read each miss: is it a chunking problem, a vocabulary gap (try hybrid search or query expansion), or a bad golden entry?

Then change one thing at a time — chunk size, overlap, `MinSimilarity`, embedding model, hybrid on/off — and re-run. That loop is how you tune a RAG system.

## 5. Generation metrics with an LLM-as-judge

For the generation half, we ask an LLM to grade each answer:

```bash
dotnet run -- --judge
```

| Metric | Question the judge answers |
|--------|----------------------------|
| **Faithfulness** | Is every claim in the answer supported by the retrieved context? (catches hallucination) |
| **Answer relevance** | Does the answer actually address the question? (catches evasive or off-topic answers) |

```csharp
ChatMessage.System("""
    faithfulness: 1 if EVERY claim in the answer is supported by the context, else 0.
    relevance:    1 if the answer actually addresses the question, else 0.
    Reply ONLY with JSON: {"faithfulness": 0 or 1, "relevance": 0 or 1, "reason": "..."}
    """)
```

Caveats you should know:

- **Binary scores are more reliable than 1–10 scales.** Judges are inconsistent on fine-grained scales.
- **A small local model is a weak judge.** Use the strongest model you can for evaluation, even if production uses a small one — evaluation runs rarely.
- **Spot-check the judge.** Read 10–20 verdicts by hand before trusting the numbers.
- Libraries such as `Microsoft.Extensions.AI.Evaluation` and frameworks like Ragas provide ready-made evaluators (groundedness, relevance, completeness) if you want more than this harness.

## 6. Make evaluation part of CI

Treat the golden set like unit tests:

1. Commit `golden-set.json` alongside the code.
2. Run the retrieval evaluation in CI on every change to chunking, prompts, models or search SQL.
3. Fail the build if Hit@K or MRR drops below a baseline (for example, by more than 5 points).
4. Run the slower judge evaluation nightly or before releases.

A regression in retrieval is invisible in code review — a prompt tweak or a dependency bump can quietly halve your hit rate. Automated evaluation is the only reliable guard.

## 7. Production checklist

### Retrieval quality
- [ ] Golden dataset of 30+ real questions, including out-of-scope ones
- [ ] Hit@K / MRR baseline recorded; evaluation runs in CI
- [ ] `MinSimilarity` tuned on real data, not guessed
- [ ] Hybrid search enabled if users search for codes, names, SKUs or numbers

### Performance
- [ ] HNSW index in place; `EXPLAIN ANALYZE` confirms it is used at production row counts
- [ ] `hnsw.ef_search` tuned for your recall/latency target
- [ ] Embedding requests batched during ingestion
- [ ] Query embeddings cached for frequent questions (e.g. `HybridCache` / Redis keyed on normalised query + model)
- [ ] Streaming enabled for chat UIs; time-to-first-token monitored
- [ ] GPU or a hosted model endpoint for generation at real traffic levels — CPU inference is fine for development only

### Security
- [ ] Authentication and authorisation on every endpoint; the Hangfire dashboard is protected
- [ ] **Document-level permissions enforced in the search query** (tenant/ACL filters in SQL) — never "retrieve everything, filter later in the prompt"
- [ ] Prompt-injection defences: delimiters, "context is data" rule, only trusted sources ingested, no side-effecting tools without authorisation
- [ ] Input limits (question length, history size, upload size) — already enforced by the validators in Part 08
- [ ] PII review of what is ingested and what is logged; prompts and answers may contain personal data

### Observability
- [ ] Log per request: original and rewritten query, retrieved chunk ids and scores, model names, token counts, latency per stage
- [ ] OpenTelemetry traces across API → embedding → database → LLM
- [ ] Dashboards for "I don't know" rate, empty retrievals, p95 latency, error and circuit-breaker rates
- [ ] User feedback (thumbs up/down) stored with the trace id, and the bad cases fed back into the golden set

### Operations
- [ ] EF Core migrations instead of `EnsureCreated`
- [ ] **Embedding model upgrade plan:** add a new column or table for the new model, backfill in the background, evaluate, switch reads, then drop the old vectors. The `embedding_model` column from Part 08 makes this safe.
- [ ] Re-ingestion on document change (webhooks or scheduled sync) with content hashes to skip unchanged files
- [ ] Backups include the vector tables; restore is tested
- [ ] Resilience policies (timeouts, retries, circuit breaker) tuned for the real model endpoint

### Cost
- [ ] Track tokens per request; trim the context to what actually helps (top-K is a cost lever)
- [ ] Skip the LLM entirely when retrieval finds nothing (already done in Part 08)
- [ ] Cache answers for repeated questions where freshness allows

## 8. Where to go next

- **Agentic RAG:** let the model decide when and what to search, using tool calling, across several sources.
- **GraphRAG:** build a knowledge graph from documents for questions that need connections across many documents.
- **Multimodal RAG:** embed images, tables and diagrams, not just text.
- **Fine-tuned embeddings:** train an embedding model on your domain's question/passage pairs — your golden set is the start of that training data.

## Series wrap-up

You started with a raw HTTP call to a local model and finished with a production-shaped RAG service:

| Part | You learned to... |
|------|-------------------|
| 01 | Call an LLM, stream tokens and get structured JSON |
| 02 | Turn text into embeddings and compare meaning |
| 03 | Build a vector store and understand ANN indexes |
| 04 | Use PostgreSQL + pgvector with HNSW |
| 05 | Chunk documents so retrieval works |
| 06 | Assemble a grounded, cited RAG pipeline |
| 07 | Add hybrid search, query rewriting and re-ranking |
| 08 | Ship it as a Clean Architecture API with background ingestion and resilience |
| 09 | Measure it and run it in production |

The most important habit to keep: **change one thing, measure, repeat.**

---

[← Back to the series index](../README.md)
