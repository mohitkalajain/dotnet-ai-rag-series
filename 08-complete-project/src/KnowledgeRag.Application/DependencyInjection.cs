using FluentValidation;
using KnowledgeRag.Application.Behaviors;
using KnowledgeRag.Application.Rag;
using Microsoft.Extensions.DependencyInjection;

namespace KnowledgeRag.Application;

public static class DependencyInjection
{
    public static IServiceCollection AddApplication(this IServiceCollection services)
    {
        var assembly = typeof(DependencyInjection).Assembly;

        services.AddMediatR(cfg =>
        {
            cfg.RegisterServicesFromAssembly(assembly);
            cfg.AddOpenBehavior(typeof(ValidationBehavior<,>));
            cfg.AddOpenStreamBehavior(typeof(StreamValidationBehavior<,>));
        });

        services.AddValidatorsFromAssembly(assembly, includeInternalTypes: true);
        services.AddScoped<RagContextBuilder>();

        return services;
    }
}
