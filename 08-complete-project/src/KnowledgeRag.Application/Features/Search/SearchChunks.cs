using FluentValidation;
using KnowledgeRag.Application.Abstractions;
using MediatR;

namespace KnowledgeRag.Application.Features.Search;

/// <summary>Retrieval only, no LLM — invaluable for debugging "why did it answer that?".</summary>
public sealed record SearchChunksQuery(string Query, int TopK = 5) : IRequest<IReadOnlyList<SearchHit>>;

public sealed class SearchChunksValidator : AbstractValidator<SearchChunksQuery>
{
    public SearchChunksValidator()
    {
        RuleFor(x => x.Query).NotEmpty().MaximumLength(2000);
        RuleFor(x => x.TopK).InclusiveBetween(1, 50);
    }
}

public sealed class SearchChunksHandler(IEmbeddingService embeddings, IHybridSearchService search)
    : IRequestHandler<SearchChunksQuery, IReadOnlyList<SearchHit>>
{
    public async Task<IReadOnlyList<SearchHit>> Handle(SearchChunksQuery request, CancellationToken cancellationToken)
    {
        var vector = await embeddings.EmbedQueryAsync(request.Query, cancellationToken);
        return await search.SearchAsync(request.Query, vector, request.TopK, Math.Max(request.TopK * 4, 20), cancellationToken);
    }
}
