using System.Runtime.CompilerServices;
using FluentValidation;
using MediatR;

namespace KnowledgeRag.Application.Behaviors;

/// <summary>
/// Runs every FluentValidation validator registered for the request before the handler.
/// Handlers can assume their input is valid.
/// </summary>
public sealed class ValidationBehavior<TRequest, TResponse>(IEnumerable<IValidator<TRequest>> validators)
    : IPipelineBehavior<TRequest, TResponse> where TRequest : notnull
{
    public async Task<TResponse> Handle(TRequest request, RequestHandlerDelegate<TResponse> next, CancellationToken cancellationToken)
    {
        await ValidationRunner.ValidateAsync(validators, request, cancellationToken);
        return await next();
    }
}

/// <summary>The same guarantee for streaming requests (IStreamRequest).</summary>
public sealed class StreamValidationBehavior<TRequest, TResponse>(IEnumerable<IValidator<TRequest>> validators)
    : IStreamPipelineBehavior<TRequest, TResponse> where TRequest : notnull
{
    public async IAsyncEnumerable<TResponse> Handle(
        TRequest request,
        StreamHandlerDelegate<TResponse> next,
        [EnumeratorCancellation] CancellationToken cancellationToken)
    {
        await ValidationRunner.ValidateAsync(validators, request, cancellationToken);
        await foreach (var item in next().WithCancellation(cancellationToken))
            yield return item;
    }
}

internal static class ValidationRunner
{
    public static async Task ValidateAsync<TRequest>(IEnumerable<IValidator<TRequest>> validators, TRequest request, CancellationToken ct)
    {
        var list = validators as IValidator<TRequest>[] ?? validators.ToArray();
        if (list.Length == 0) return;

        var context = new ValidationContext<TRequest>(request);
        var results = await Task.WhenAll(list.Select(v => v.ValidateAsync(context, ct)));
        var failures = results.SelectMany(r => r.Errors).Where(f => f is not null).ToList();

        if (failures.Count > 0) throw new ValidationException(failures);
    }
}
