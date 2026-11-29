# Part 01 — AI & LLM Fundamentals for .NET Developers

> **Series:** AI, RAG & Vector Databases with .NET · **Next:** [Part 02 — Embeddings](../02-embeddings/README.md)

Before we can build retrieval-augmented generation, we need a clear mental model of the thing we are augmenting: the large language model. In this article we cover what an LLM actually does, the vocabulary you will see throughout the series, and we write a small, dependency-free C# client that talks to a model running on your own machine.

## What you will learn

- What an LLM is (and is not) in practical, engineering terms
- Tokens, context windows, temperature and system prompts
- Why the model is stateless and how conversations really work
- Streaming responses and forcing structured JSON output
- The "knowledge problem" that motivates RAG

## 1. An LLM is a next-token predictor

Strip away the marketing and an LLM is a function:

```
f(sequence of tokens) → probability distribution over the next token
```

Generation is a loop: predict a token, append it, predict again, until a stop token appears or a length limit is reached. Everything else — chat, reasoning, "tool use" — is built on top of that loop with carefully formatted input.

Two consequences matter for us as engineers:

1. **The model only knows what was in its training data plus what you put in the prompt.** It has no access to your database, your PDFs or yesterday's news.
2. **It always produces fluent text, even when it does not know the answer.** Fluency is not accuracy. This is what people call *hallucination*.

## 2. The vocabulary

| Term | Meaning | Why you care |
|------|---------|--------------|
| **Token** | A chunk of text, roughly ¾ of an English word | Limits and costs are measured in tokens |
| **Context window** | Max tokens the model can see at once (prompt + answer) | Caps how much retrieved text you can inject in RAG |
| **Temperature** | Randomness of sampling (0 = near-deterministic) | Use 0–0.3 for factual/RAG answers, higher for creative work |
| **System prompt** | Instructions that frame the whole conversation | Where you put rules like "answer only from the context" |
| **Inference** | Running the model to produce output | Happens locally with Ollama — no API key |

## 3. Running a model locally with Ollama

[Ollama](https://ollama.com) packages open models behind a simple HTTP API. From the repository root:

```bash
docker compose up -d
docker exec -it ai-series-ollama ollama pull llama3.2
```

Test it with curl:

```bash
curl http://localhost:11434/api/chat -d '{
  "model": "llama3.2",
  "messages": [{ "role": "user", "content": "Hello!" }],
  "stream": false
}'
```

That JSON request is the whole protocol. Let's wrap it in C#.

## 4. A typed chat client in ~80 lines

Open [`src/HelloOllama/OllamaChatClient.cs`](src/HelloOllama/OllamaChatClient.cs). The important pieces:

```csharp
public sealed record ChatMessage(string Role, string Content);

public sealed class OllamaChatClient(HttpClient http, string model)
{
    public async Task<string> ChatAsync(IEnumerable<ChatMessage> messages,
        ChatOptions? options = null, string? format = null, CancellationToken ct = default)
    {
        var request = BuildRequest(messages, options, stream: false, format);
        using var response = await http.PostAsJsonAsync("/api/chat", request, Json, ct);
        response.EnsureSuccessStatusCode();
        var body = await response.Content.ReadFromJsonAsync<ChatResponse>(Json, ct);
        return body!.Message?.Content ?? string.Empty;
    }
}
```

We intentionally avoid SDKs here. Libraries such as `Microsoft.Extensions.AI` and `OllamaSharp` are great (and you can swap them in later), but seeing the raw request makes every later concept — embeddings, prompts, context — far less magical.

## 5. System prompts shape behaviour

```csharp
await client.ChatAsync(
[
    ChatMessage.System("You are a senior .NET architect. Answer in at most 3 bullet points."),
    ChatMessage.User("When should I use CQRS?")
], new ChatOptions(Temperature: 0.2));
```

The system message is just another message with the role `system`, but models are trained to treat it as the highest-priority instruction. In RAG, the system prompt is where we will say *"Answer only using the provided context. If the answer is not in the context, say you don't know."*

## 6. The model is stateless

Every call is independent. If you want a conversation, **you** send the full history each time:

```csharp
var history = new List<ChatMessage> { ChatMessage.User("My name is Mohit.") };
history.Add(ChatMessage.Assistant(await client.ChatAsync(history)));
history.Add(ChatMessage.User("What is my name?"));
await client.ChatAsync(history); // works only because we re-sent the history
```

This is important: the history consumes context-window tokens. Long chats eventually need trimming or summarisation — and in RAG, the retrieved documents compete for the same space.

## 7. Streaming

Users perceive streaming answers as much faster. Ollama streams NDJSON — one JSON object per line:

```csharp
using var response = await http.SendAsync(request, HttpCompletionOption.ResponseHeadersRead, ct);
using var reader = new StreamReader(await response.Content.ReadAsStreamAsync(ct));
while (await reader.ReadLineAsync(ct) is { } line)
{
    var chunk = JsonSerializer.Deserialize<ChatResponse>(line, Json);
    if (chunk?.Message?.Content is { Length: > 0 } token) yield return token;
    if (chunk?.Done == true) yield break;
}
```

`HttpCompletionOption.ResponseHeadersRead` is the key detail: without it, `HttpClient` buffers the entire body and you lose the streaming effect. Exposing the result as `IAsyncEnumerable<string>` lets callers use `await foreach`, and later lets ASP.NET Core stream it straight to the browser.

## 8. Structured output

Passing `"format": "json"` constrains the model to emit valid JSON, which you can deserialize into a record:

```csharp
var json = await client.ChatAsync(
[
    ChatMessage.System("Reply ONLY with JSON: {\"product\": string, \"quantity\": number, \"city\": string}"),
    ChatMessage.User("Please send 3 boxes of almonds to Pune.")
], new ChatOptions(Temperature: 0), format: "json");

var order = JsonSerializer.Deserialize<Order>(json, webOptions);
```

We will reuse this trick in Part 07 to make the model rewrite queries and score documents in a machine-readable way.

## 9. The knowledge problem

Run demo 6:

```
What is the refund window at Northwind Store for perishable goods?
```

The model answers confidently — and wrongly, because "Northwind Store" is our fictional company and its policy exists only in `sample-data/refund-policy.md`. You have three options:

| Option | Cost | Freshness | Verdict |
|--------|------|-----------|---------|
| Fine-tune the model on your docs | High; retrain on every change | Poor | Rarely the right first step |
| Paste all docs into the prompt | Exceeds the context window quickly | Good | Works only for tiny corpora |
| **Retrieve the relevant pieces, then prompt** | Low | Excellent | **This is RAG** |

To retrieve "relevant" pieces we need a way to compare *meaning*, not just keywords. That is what embeddings give us — the topic of Part 02.

## Run the example

```bash
cd 01-ai-llm-fundamentals/src/HelloOllama
dotnet run
```

Environment variables: `OLLAMA_URL` (default `http://localhost:11434`), `CHAT_MODEL` (default `llama3.2`).

## Key takeaways

- An LLM predicts the next token; it does not "look things up".
- The model is stateless — conversation history is your responsibility.
- Low temperature + a strict system prompt is the baseline for factual answers.
- Your private, changing data must be brought to the model at query time. That is RAG.

---

**Next:** [Part 02 — Embeddings: Turning Text into Numbers →](../02-embeddings/README.md)
