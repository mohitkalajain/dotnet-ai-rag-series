namespace KnowledgeRag.Domain.Enums;

public enum DocumentStatus
{
    Pending = 0,     // uploaded, waiting for the background job
    Processing = 1,  // being chunked and embedded
    Ready = 2,       // searchable
    Failed = 3       // ingestion failed; see Document.Error
}
