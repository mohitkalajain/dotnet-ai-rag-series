using KnowledgeRag.Domain.Entities;
using Microsoft.EntityFrameworkCore;
using Microsoft.EntityFrameworkCore.ChangeTracking;
using Microsoft.EntityFrameworkCore.Metadata.Builders;
using NpgsqlTypes;
using Pgvector;

namespace KnowledgeRag.Infrastructure.Persistence.Configurations;

public sealed class DocumentConfiguration : IEntityTypeConfiguration<Document>
{
    public void Configure(EntityTypeBuilder<Document> builder)
    {
        builder.ToTable("documents");
        builder.HasKey(d => d.Id);
        builder.Property(d => d.Id).HasColumnName("id").ValueGeneratedNever();
        builder.Property(d => d.Title).HasColumnName("title").HasMaxLength(200).IsRequired();
        builder.Property(d => d.FileName).HasColumnName("file_name").HasMaxLength(260).IsRequired();
        builder.Property(d => d.Content).HasColumnName("content").IsRequired();
        builder.Property(d => d.ContentHash).HasColumnName("content_hash").HasMaxLength(64).IsRequired();
        builder.Property(d => d.Status).HasColumnName("status").HasConversion<string>().HasMaxLength(20);
        builder.Property(d => d.Error).HasColumnName("error").HasMaxLength(2000);
        builder.Property(d => d.CreatedAt).HasColumnName("created_at");
        builder.Property(d => d.ProcessedAt).HasColumnName("processed_at");

        builder.HasIndex(d => d.ContentHash).IsUnique();
        builder.HasIndex(d => d.Status);

        builder.HasMany(d => d.Chunks)
            .WithOne()
            .HasForeignKey(c => c.DocumentId)
            .OnDelete(DeleteBehavior.Cascade);

        // The domain exposes a read-only collection backed by a private field.
        builder.Navigation(d => d.Chunks).UsePropertyAccessMode(PropertyAccessMode.Field);
    }
}

public sealed class DocumentChunkConfiguration : IEntityTypeConfiguration<DocumentChunk>
{
    public const int EmbeddingDimensions = 768; // nomic-embed-text

    public void Configure(EntityTypeBuilder<DocumentChunk> builder)
    {
        builder.ToTable("document_chunks");
        builder.HasKey(c => c.Id);
        builder.Property(c => c.Id).HasColumnName("id").ValueGeneratedNever();
        builder.Property(c => c.DocumentId).HasColumnName("document_id");
        builder.Property(c => c.Index).HasColumnName("chunk_index");
        builder.Property(c => c.Heading).HasColumnName("heading").HasMaxLength(500);
        builder.Property(c => c.Content).HasColumnName("content").IsRequired();
        builder.Property(c => c.EmbeddingModel).HasColumnName("embedding_model").HasMaxLength(100).IsRequired();
        builder.Property(c => c.TokenCount).HasColumnName("token_count");

        // float[] in the domain  <->  vector(768) in Postgres
        builder.Property(c => c.Embedding)
            .HasColumnName("embedding")
            .HasColumnType($"vector({EmbeddingDimensions})")
            .HasConversion(
                v => new Vector(v),
                v => v.ToArray(),
                new ValueComparer<float[]>(
                    (a, b) => a!.SequenceEqual(b!),
                    v => v.Aggregate(17, (hash, f) => HashCode.Combine(hash, f)),
                    v => v.ToArray()))
            .IsRequired();

        // Approximate nearest-neighbour index for cosine distance (see Part 04).
        builder.HasIndex(c => c.Embedding)
            .HasMethod("hnsw")
            .HasOperators("vector_cosine_ops")
            .HasStorageParameter("m", 16)
            .HasStorageParameter("ef_construction", 64);

        // Full-text search column for the keyword half of hybrid search (see Part 07).
        builder.Property<NpgsqlTsVector>("SearchVector")
            .HasColumnName("search_vector")
            .HasComputedColumnSql("to_tsvector('english', coalesce(heading, '') || ' ' || content)", stored: true);
        builder.HasIndex("SearchVector").HasMethod("GIN");

        builder.HasIndex(c => new { c.DocumentId, c.Index }).IsUnique();
    }
}
