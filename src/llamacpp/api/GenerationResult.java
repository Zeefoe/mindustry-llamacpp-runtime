package llamacpp.api;

/** Result of a completed chat or raw-text generation. */
public record GenerationResult(
        String text,
        FinishReason finishReason,
        int promptTokens,
        int generatedTokens,
        long durationNanos
) {
    public double tokensPerSecond() {
        if (durationNanos <= 0L || generatedTokens <= 0) return 0d;
        return generatedTokens / (durationNanos / 1_000_000_000d);
    }
}
