package llamacpp.api;

/**
 * Options used when loading a model and creating its context.
 * All values have safe CPU-only defaults; use the fluent setters to override.
 */
public final class ModelOptions {
    private int contextSize = 4096;
    private int batchSize = 512;
    private int microBatchSize = 512;
    private int gpuLayers = 0;
    private int threads = 0;
    private boolean useMmap = true;
    private boolean useMlock = false;

    public static ModelOptions defaults() {
        return new ModelOptions();
    }

    public ModelOptions copy() {
        ModelOptions copy = new ModelOptions();
        copy.contextSize = contextSize;
        copy.batchSize = batchSize;
        copy.microBatchSize = microBatchSize;
        copy.gpuLayers = gpuLayers;
        copy.threads = threads;
        copy.useMmap = useMmap;
        copy.useMlock = useMlock;
        return copy;
    }

    /** Context window in tokens. Must be positive. */
    public ModelOptions contextSize(int contextSize) {
        this.contextSize = contextSize;
        return this;
    }

    public int contextSize() {
        return contextSize;
    }

    /** Logical batch size in tokens. Must be positive. */
    public ModelOptions batchSize(int batchSize) {
        this.batchSize = batchSize;
        return this;
    }

    public int batchSize() {
        return batchSize;
    }

    /** Physical (micro) batch size in tokens. Must be positive. */
    public ModelOptions microBatchSize(int microBatchSize) {
        this.microBatchSize = microBatchSize;
        return this;
    }

    public int microBatchSize() {
        return microBatchSize;
    }

    /** Number of layers to offload to the GPU; 0 means CPU only. */
    public ModelOptions gpuLayers(int gpuLayers) {
        this.gpuLayers = gpuLayers;
        return this;
    }

    public int gpuLayers() {
        return gpuLayers;
    }

    /** CPU threads for generation and prompt processing; 0 lets llama.cpp choose. */
    public ModelOptions threads(int threads) {
        this.threads = threads;
        return this;
    }

    public int threads() {
        return threads;
    }

    public ModelOptions useMmap(boolean useMmap) {
        this.useMmap = useMmap;
        return this;
    }

    public boolean useMmap() {
        return useMmap;
    }

    public ModelOptions useMlock(boolean useMlock) {
        this.useMlock = useMlock;
        return this;
    }

    public boolean useMlock() {
        return useMlock;
    }
}
