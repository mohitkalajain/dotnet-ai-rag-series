using FluentValidation;
using KnowledgeRag.Application.Abstractions;
using KnowledgeRag.Application.Common;
using KnowledgeRag.Application.Rag;
using MediatR;
using Microsoft.Extensions.Options;

namespace KnowledgeRag.Application.Features.Chat;

public sealed record ChatHistoryItem(string Role, string Content);

public sealed record SourceDto(int Number, Guid DocumentId, string DocumentTitle, string? Heading, string Excerpt, double Similarity);

public sealed record AnswerResponse(string Answer, string SearchQuery, IReadOnlyList<SourceDto> Sources, string Model);

// ---------------------------------------------------------------- Query

public sealed record AskQuestionQuery(string Question, IReadOnlyList<ChatHistoryItem>? History = null) : IRequest<AnswerResponse>;

// ---------------------------------------------------------------- Validation

public sealed class AskQuestionValidator : AbstractValidator<AskQuestionQuery>
{
    public AskQuestionValidator()
    {
        RuleFor(x => x.Question).NotEmpty().MaximumLength(2000);
        RuleFor(x => x.History).Must(h => h is null || h.Count <= 20)
            .WithMessage("History can contain at most 20 messages.");
        RuleForEach(x => x.History).ChildRules(item =>
        {
            item.RuleFor(i => i.Role).Must(r => r is "user" or "assistant")
                .WithMessage("History role must be 'user' or 'assistant'.");
            item.RuleFor(i => i.Content).NotEmpty().MaximumLength(4000);
        });
    }
}

// ---------------------------------------------------------------- Handler

public sealed class AskQuestionHandler(RagContextBuilder contextBuilder, IChatService chat, IOptions<RagOptions> options)
    : IRequestHandler<AskQuestionQuery, AnswerResponse>
{
    public async Task<AnswerResponse> Handle(AskQuestionQuery request, CancellationToken cancellationToken)
    {
        var context = await contextBuilder.BuildAsync(request.Question, request.History.ToTurns(), cancellationToken);

        // Nothing relevant was retrieved: answer deterministically, skip the LLM call.
        if (!context.HasContext)
            return new AnswerResponse(RagContextBuilder.NoAnswer, context.SearchQuery, [], chat.ModelName);

        var answer = await chat.CompleteAsync(context.Messages, options.Value.Temperature, cancellationToken);
        return new AnswerResponse(answer.Trim(), context.SearchQuery, context.Sources.ToSourceDtos(), chat.ModelName);
    }
}

internal static class ChatMappings
{
    public static IReadOnlyList<ChatTurn> ToTurns(this IReadOnlyList<ChatHistoryItem>? history) =>
        history?.Select(h => new ChatTurn(h.Role, h.Content)).ToList() ?? [];

    public static IReadOnlyList<SourceDto> ToSourceDtos(this IReadOnlyList<SearchHit> hits) =>
        hits.Select((h, i) => new SourceDto(
            i + 1, h.DocumentId, h.DocumentTitle, h.Heading,
            h.Content.Length > 300 ? h.Content[..300] + "…" : h.Content,
            Math.Round(h.Similarity, 3))).ToList();
}
