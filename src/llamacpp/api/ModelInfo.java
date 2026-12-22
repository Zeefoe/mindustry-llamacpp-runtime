package llamacpp.api;

/** Immutable metadata about a loaded GGUF model. */
public record ModelInfo(
        String id,
        String path,
        String description,
        int contextTrain,
        int embeddingSize
) {
}
