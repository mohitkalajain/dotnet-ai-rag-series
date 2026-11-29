using Hangfire;
using Hangfire.PostgreSql;
using KnowledgeRag.Application.Abstractions;
using KnowledgeRag.Application.Common;
using KnowledgeRag.Infrastructure.Ai;
using KnowledgeRag.Infrastructure.Chunking;
using KnowledgeRag.Infrastructure.Jobs;
using KnowledgeRag.Infrastructure.Persistence;
using KnowledgeRag.Infrastructure.Persistence.Configurations;
using KnowledgeRag.Infrastructure.Search;
using Microsoft.EntityFrameworkCore;
using Microsoft.Extensions.Configuration;
using Microsoft.Extensions.DependencyInjection;
using Microsoft.Extensions.Http.Resilience;
using Microsoft.Extensions.Options;
using Pgvector.EntityFrameworkCore;

namespace KnowledgeRag.Infrastructure;

public static class DependencyInjection
{
    public static IServiceCollection AddInfrastructure(this IServiceCollection services, IConfiguration configuration)
    {
        var connectionString = configuration.GetConnectionString("Postgres")
                               ?? throw new InvalidOperationException("ConnectionStrings:Postgres is not configured.");

        services.AddSingleton(TimeProvider.System);

        // ---------------- Options ----------------
        services.AddOptions<RagOptions>().Bind(configuration.GetSection(RagOptions.SectionName)).ValidateOnStart();
        services.AddOptions<OllamaOptions>().Bind(configuration.GetSection(OllamaOptions.SectionName))
            .Validate(o => Uri.TryCreate(o.BaseUrl, UriKind.Absolute, out _), "Ollama:BaseUrl must be an absolute URL.")
            .Validate(o => o.EmbeddingDimensions == DocumentChunkConfiguration.EmbeddingDimensions,
                $"Ollama:EmbeddingDimensions must match the vector column ({DocumentChunkConfiguration.EmbeddingDimensions}).")
            .ValidateOnStart();

        // ---------------- Persistence ----------------
        services.AddDbContext<AppDbContext>(options =>
            options.UseNpgsql(connectionString, npgsql => npgsql.UseVector()));
        services.AddScoped<IApplicationDbContext>(sp => sp.GetRequiredService<AppDbContext>());

        // ---------------- Retrieval & chunking ----------------
        services.AddScoped<IHybridSearchService, PgHybridSearchService>();
        services.AddSingleton<ITextChunker, MarkdownChunker>();

        // ---------------- AI clients with Polly resilience ----------------
        // Standard pipeline = rate limiter → total timeout → retry (exponential + jitter)
        //                     → circuit breaker → per-attempt timeout.
        services.AddHttpClient<IEmbeddingService, OllamaEmbeddingService>(ConfigureOllama)
            .AddStandardResilienceHandler(o =>
            {
                o.AttemptTimeout.Timeout = TimeSpan.FromSeconds(60);
                o.TotalRequestTimeout.Timeout = TimeSpan.FromMinutes(3);
                o.CircuitBreaker.SamplingDuration = TimeSpan.FromMinutes(2); // must be ≥ 2 × attempt timeout
                o.Retry.MaxRetryAttempts = 3;
            });

        services.AddHttpClient<IChatService, OllamaChatService>(ConfigureOllama)
            .AddStandardResilienceHandler(o =>
            {
                // Generation is slow on CPU; streaming responses keep the connection open for a while.
                o.AttemptTimeout.Timeout = TimeSpan.FromMinutes(2);
                o.TotalRequestTimeout.Timeout = TimeSpan.FromMinutes(5);
                o.CircuitBreaker.SamplingDuration = TimeSpan.FromMinutes(5);
                o.Retry.MaxRetryAttempts = 2;
            });

        // ---------------- Background jobs ----------------
        services.AddHangfire(config => config
            .SetDataCompatibilityLevel(CompatibilityLevel.Version_180)
            .UseSimpleAssemblyNameTypeSerializer()
            .UseRecommendedSerializerSettings()
            .UsePostgreSqlStorage(storage => storage.UseNpgsqlConnection(connectionString)));

        services.AddHangfireServer(o =>
        {
            o.WorkerCount = Math.Max(2, Environment.ProcessorCount / 2); // embedding is CPU-heavy locally
            o.Queues = ["default"];
        });

        services.AddScoped<IIngestionQueue, HangfireIngestionQueue>();
        services.AddScoped<DocumentIngestionJob>();

        return services;
    }

    private static void ConfigureOllama(IServiceProvider sp, HttpClient client)
    {
        var options = sp.GetRequiredService<IOptions<OllamaOptions>>().Value;
        client.BaseAddress = new Uri(options.BaseUrl);
        client.Timeout = Timeout.InfiniteTimeSpan; // timeouts are owned by the resilience pipeline
    }
}
