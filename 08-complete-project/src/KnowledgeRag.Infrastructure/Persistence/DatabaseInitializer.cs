using Microsoft.EntityFrameworkCore;
using Microsoft.Extensions.DependencyInjection;
using Microsoft.Extensions.Logging;
using Npgsql;

namespace KnowledgeRag.Infrastructure.Persistence;

public static class DatabaseInitializer
{
    /// <summary>
    /// Applies EF Core migrations when the project has them; otherwise creates the schema directly
    /// so the demo runs with zero setup. For production, generate migrations:
    ///   dotnet ef migrations add InitialCreate -p src/KnowledgeRag.Infrastructure -s src/KnowledgeRag.Api
    /// </summary>
    public static async Task InitializeDatabaseAsync(this IServiceProvider services, CancellationToken ct = default)
    {
        await using var scope = services.CreateAsyncScope();
        var db = scope.ServiceProvider.GetRequiredService<AppDbContext>();
        var logger = scope.ServiceProvider.GetRequiredService<ILoggerFactory>().CreateLogger(nameof(DatabaseInitializer));

        if (db.Database.GetMigrations().Any())
        {
            logger.LogInformation("Applying EF Core migrations...");
            await db.Database.MigrateAsync(ct);
        }
        else
        {
            logger.LogInformation("No migrations found; ensuring schema exists (demo mode).");
            await db.Database.EnsureCreatedAsync(ct);
        }

        // If the vector extension was created just now, refresh Npgsql's type cache.
        await db.Database.OpenConnectionAsync(ct);
        try
        {
            await ((NpgsqlConnection)db.Database.GetDbConnection()).ReloadTypesAsync();
        }
        finally
        {
            await db.Database.CloseConnectionAsync();
        }
    }
}
