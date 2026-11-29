namespace EmbeddingsDemo;

public static class VectorMath
{
    /// <summary>Dot product: sum of element-wise products.</summary>
    public static float Dot(ReadOnlySpan<float> a, ReadOnlySpan<float> b)
    {
        if (a.Length != b.Length) throw new ArgumentException("Vectors must have the same dimension.");
        float sum = 0;
        for (var i = 0; i < a.Length; i++) sum += a[i] * b[i];
        return sum;
    }

    /// <summary>Euclidean length (L2 norm).</summary>
    public static float Magnitude(ReadOnlySpan<float> v) => MathF.Sqrt(Dot(v, v));

    /// <summary>
    /// Cosine similarity: the cosine of the angle between two vectors.
    /// 1 = same direction (same meaning), 0 = unrelated, -1 = opposite.
    /// </summary>
    public static float CosineSimilarity(ReadOnlySpan<float> a, ReadOnlySpan<float> b)
    {
        var denominator = Magnitude(a) * Magnitude(b);
        return denominator == 0 ? 0 : Dot(a, b) / denominator;
    }

    /// <summary>Euclidean (L2) distance — smaller means more similar.</summary>
    public static float EuclideanDistance(ReadOnlySpan<float> a, ReadOnlySpan<float> b)
    {
        float sum = 0;
        for (var i = 0; i < a.Length; i++)
        {
            var d = a[i] - b[i];
            sum += d * d;
        }
        return MathF.Sqrt(sum);
    }

    /// <summary>Scales a vector to length 1. For unit vectors, cosine similarity == dot product.</summary>
    public static float[] Normalize(ReadOnlySpan<float> v)
    {
        var magnitude = Magnitude(v);
        var result = new float[v.Length];
        if (magnitude == 0) return result;
        for (var i = 0; i < v.Length; i++) result[i] = v[i] / magnitude;
        return result;
    }
}
