using System.Text.Json;
using HelloOllama;

var baseUrl = Environment.GetEnvironmentVariable("OLLAMA_URL") ?? "http://localhost:11434";
var model = Environment.GetEnvironmentVariable("CHAT_MODEL") ?? "llama3.2";

using var http = new HttpClient { BaseAddress = new Uri(baseUrl), Timeout = TimeSpan.FromMinutes(5) };
var client = new OllamaChatClient(http, model);

// ---------------------------------------------------------------
// Demo 1: a single question
// ---------------------------------------------------------------
Console.WriteLine("=== Demo 1: single prompt ===");
var answer = await client.ChatAsync([ChatMessage.User("Explain what a large language model is in two sentences.")]);
Console.WriteLine(answer);

// ---------------------------------------------------------------
// Demo 2: a system prompt shapes behaviour
// ---------------------------------------------------------------
Console.WriteLine("\n=== Demo 2: system prompt ===");
answer = await client.ChatAsync(
[
    ChatMessage.System("You are a senior .NET architect. Answer in at most 3 bullet points."),
    ChatMessage.User("When should I use CQRS?")
], new ChatOptions(Temperature: 0.2));
Console.WriteLine(answer);

// ---------------------------------------------------------------
// Demo 3: the model is stateless — YOU keep the history
// ---------------------------------------------------------------
Console.WriteLine("\n=== Demo 3: multi-turn conversation ===");
var history = new List<ChatMessage>
{
    ChatMessage.System("You are a concise assistant."),
    ChatMessage.User("My name is Mohit and I build APIs in .NET.")
};
var reply = await client.ChatAsync(history);
history.Add(ChatMessage.Assistant(reply));
history.Add(ChatMessage.User("What is my name and what do I build?"));
Console.WriteLine(await client.ChatAsync(history));

// ---------------------------------------------------------------
// Demo 4: streaming tokens
// ---------------------------------------------------------------
Console.WriteLine("\n=== Demo 4: streaming ===");
await foreach (var token in client.StreamAsync([ChatMessage.User("Write a haiku about garbage collection.")]))
{
    Console.Write(token);
}
Console.WriteLine();

// ---------------------------------------------------------------
// Demo 5: structured JSON output
// ---------------------------------------------------------------
Console.WriteLine("\n=== Demo 5: JSON output ===");
var json = await client.ChatAsync(
[
    ChatMessage.System("Extract data and reply ONLY with JSON: {\"product\": string, \"quantity\": number, \"city\": string}"),
    ChatMessage.User("Please send 3 boxes of almonds to Pune.")
], new ChatOptions(Temperature: 0), format: "json");

var order = JsonSerializer.Deserialize<Order>(json, new JsonSerializerOptions(JsonSerializerDefaults.Web));
Console.WriteLine($"Parsed: {order}");

// ---------------------------------------------------------------
// Demo 6: hallucination — the motivation for RAG
// ---------------------------------------------------------------
Console.WriteLine("\n=== Demo 6: the knowledge problem ===");
Console.WriteLine(await client.ChatAsync([ChatMessage.User("What is the refund window at Northwind Store for perishable goods?")]));
Console.WriteLine("\n(The model has never seen Northwind's policy — whatever it said above is a guess. Article 06 fixes this.)");

internal sealed record Order(string Product, int Quantity, string City);
