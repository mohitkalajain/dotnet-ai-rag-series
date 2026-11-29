using FluentValidation;
using KnowledgeRag.Application.Common;
using Microsoft.AspNetCore.Diagnostics;
using Microsoft.AspNetCore.Mvc;
using Polly.CircuitBreaker;

namespace KnowledgeRag.Api.Middleware;

/// <summary>Maps exceptions to RFC 7807 ProblemDetails responses.</summary>
public sealed class GlobalExceptionHandler(IProblemDetailsService problemDetails, ILogger<GlobalExceptionHandler> logger) : IExceptionHandler
{
    public async ValueTask<bool> TryHandleAsync(HttpContext httpContext, Exception exception, CancellationToken cancellationToken)
    {
        (int Status, string Title, Dictionary<string, object?>? Extensions) result = exception switch
        {
            ValidationException ve => (StatusCodes.Status400BadRequest, "Validation failed",
                new Dictionary<string, object?>
                {
                    ["errors"] = ve.Errors
                        .GroupBy(e => e.PropertyName)
                        .ToDictionary(g => g.Key, g => g.Select(e => e.ErrorMessage).ToArray())
                }),
            NotFoundException => (StatusCodes.Status404NotFound, exception.Message, null),
            BrokenCircuitException => (StatusCodes.Status503ServiceUnavailable, "The AI model service is temporarily unavailable.", null),
            HttpRequestException => (StatusCodes.Status503ServiceUnavailable, "Could not reach the AI model service (is Ollama running?).", null),
            _ => (StatusCodes.Status500InternalServerError, "An unexpected error occurred.", null)
        };

        var (status, title, extensions) = result;

        if (status >= 500) logger.LogError(exception, "Unhandled exception");

        httpContext.Response.StatusCode = status;
        var problem = new ProblemDetails { Status = status, Title = title, Instance = httpContext.Request.Path };
        if (extensions is not null)
            foreach (var (key, value) in extensions) problem.Extensions[key] = value;

        return await problemDetails.TryWriteAsync(new ProblemDetailsContext
        {
            HttpContext = httpContext,
            ProblemDetails = problem,
            Exception = exception
        });
    }
}
