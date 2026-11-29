using Hangfire;
using KnowledgeRag.Api.Endpoints;
using KnowledgeRag.Api.Middleware;
using KnowledgeRag.Application;
using KnowledgeRag.Infrastructure;
using KnowledgeRag.Infrastructure.Persistence;

var builder = WebApplication.CreateBuilder(args);

builder.Services
    .AddApplication()
    .AddInfrastructure(builder.Configuration);

builder.Services.AddExceptionHandler<GlobalExceptionHandler>();
builder.Services.AddProblemDetails();
builder.Services.AddOpenApi();
builder.Services.AddHealthChecks().AddDbContextCheck<AppDbContext>("postgres");

var app = builder.Build();

await app.Services.InitializeDatabaseAsync();

app.UseExceptionHandler();

if (app.Environment.IsDevelopment())
{
    app.MapOpenApi();                       // GET /openapi/v1.json
    app.UseHangfireDashboard("/hangfire");  // local requests only by default
}

app.MapHealthChecks("/health");

var api = app.MapGroup("/api");
api.MapDocumentEndpoints();
api.MapChatEndpoints();

app.Run();

public partial class Program; // for WebApplicationFactory in integration tests
