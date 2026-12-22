package llamacpp.api;

/**
 * Runtime configuration. The mod reads these values from Mindustry's settings and
 * passes a snapshot to {@link LlamaService}; other mods may also update them at runtime.
 */
public final class LlamaConfig {
    private String defaultModelPath = "";
    private String nativeLibPath = "";
    private int contextSize = 4096;
    private int batchSize = 512;
    private int gpuLayers = 0;
    private int threads = 0;

    public static LlamaConfig defaults() {
        return new LlamaConfig();
    }

    public LlamaConfig copy() {
        LlamaConfig copy = new LlamaConfig();
        copy.defaultModelPath = defaultModelPath;
        copy.nativeLibPath = nativeLibPath;
        copy.contextSize = contextSize;
        copy.batchSize = batchSize;
        copy.gpuLayers = gpuLayers;
        copy.threads = threads;
        return copy;
    }

    public String defaultModelPath() {
        return defaultModelPath;
    }

    public LlamaConfig defaultModelPath(String defaultModelPath) {
        this.defaultModelPath = defaultModelPath == null ? "" : defaultModelPath;
        return this;
    }

    /**
     * Directory containing the llama.cpp shared libraries. Blank means auto-detect:
     * the {@code LLAMA_CPP_LIB_PATH} environment variable, then {@code ~/.llama.cpp}.
     */
    public String nativeLibPath() {
        return nativeLibPath;
    }

    public LlamaConfig nativeLibPath(String nativeLibPath) {
        this.nativeLibPath = nativeLibPath == null ? "" : nativeLibPath;
        return this;
    }

    public int contextSize() {
        return contextSize;
    }

    public LlamaConfig contextSize(int contextSize) {
        this.contextSize = contextSize;
        return this;
    }

    public int batchSize() {
        return batchSize;
    }

    public LlamaConfig batchSize(int batchSize) {
        this.batchSize = batchSize;
        return this;
    }

    public int gpuLayers() {
        return gpuLayers;
    }

    public LlamaConfig gpuLayers(int gpuLayers) {
        this.gpuLayers = gpuLayers;
        return this;
    }

    public int threads() {
        return threads;
    }

    public LlamaConfig threads(int threads) {
        this.threads = threads;
        return this;
    }
}
