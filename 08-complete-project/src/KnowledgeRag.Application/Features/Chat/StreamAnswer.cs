using System.Runtime.CompilerServices;
using FluentValidation;
using KnowledgeRag.Application.Abstractions;
using KnowledgeRag.Application.Common;
using KnowledgeRag.Application.Rag;
using MediatR;
using Microsoft.Extensions.Options;

namespace KnowledgeRag.Application.Features.Chat;

/// <summary>
/// One event in the streamed answer. The client first receives the sources,
/// then tokens as the model generates them, then "done".
/// </summary>
public sealed record AnswerEvent(string Type, string? Token = null, IReadOnlyList<SourceDto>? Sources = null)
{
    public static AnswerEvent ForSources(IReadOnlyList<SourceDto> s) => new("sources", Sources: s);
    public static AnswerEvent ForToken(string t) => new("token", Token: t);
    public static readonly AnswerEvent Done = new("done");
}

public sealed record StreamAnswerQuery(string Question, IReadOnlyList<ChatHistoryItem>? History = null) : IStreamRequest<AnswerEvent>;

public sealed class StreamAnswerValidator : AbstractValidator<StreamAnswerQuery>
{
    public StreamAnswerValidator()
    {
        RuleFor(x => x.Question).NotEmpty().MaximumLength(2000);
        RuleFor(x => x.History).Must(h => h is null || h.Count <= 20);
    }
}

public sealed class StreamAnswerHandler(RagContextBuilder contextBuilder, IChatService chat, IOptions<RagOptions> options)
    : IStreamRequestHandler<StreamAnswerQuery, AnswerEvent>
{
    public async IAsyncEnumerable<AnswerEvent> Handle(StreamAnswerQuery request, [EnumeratorCancellation] CancellationToken cancellationToken)
    {
        var context = await contextBuilder.BuildAsync(request.Question, request.History.ToTurns(), cancellationToken);

        yield return AnswerEvent.ForSources(context.Sources.ToSourceDtos());

        if (!context.HasContext)
        {
            yield return AnswerEvent.ForToken(RagContextBuilder.NoAnswer);
        }
        else
        {
            await foreach (var token in chat.StreamAsync(context.Messages, options.Value.Temperature, cancellationToken))
                yield return AnswerEvent.ForToken(token);
        }

        yield return AnswerEvent.Done;
    }
}
