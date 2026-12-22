package llamacpp.api;

import java.util.ArrayList;
import java.util.Collections;
import java.util.List;

/**
 * Sampling and generation limits. All values have sensible defaults; use the
 * fluent setters to override only what you need.
 *
 * <p>A negative seed (the default) picks a fresh random seed per request.
 */
public final class GenerationOptions {
    private int maxTokens = 256;
    private float temperature = 0.7f;
    private int topK = 40;
    private float topP = 0.95f;
    private int topPMinKeep = 1;
    private float minP = 0.05f;
    private int minPMinKeep = 1;
    private boolean greedy = false;
    private long seed = -1L;
    private int penaltyLastN = 64;
    private float penaltyRepeat = 1.1f;
    private float penaltyFreq = 0f;
    private float penaltyPresent = 0f;
    private List<String> stopStrings = Collections.emptyList();
    private boolean useChatTemplate = true;

    public static GenerationOptions defaults() {
        return new GenerationOptions();
    }

    public GenerationOptions copy() {
        GenerationOptions copy = new GenerationOptions();
        copy.maxTokens = maxTokens;
        copy.temperature = temperature;
        copy.topK = topK;
        copy.topP = topP;
        copy.topPMinKeep = topPMinKeep;
        copy.minP = minP;
        copy.minPMinKeep = minPMinKeep;
        copy.greedy = greedy;
        copy.seed = seed;
        copy.penaltyLastN = penaltyLastN;
        copy.penaltyRepeat = penaltyRepeat;
        copy.penaltyFreq = penaltyFreq;
        copy.penaltyPresent = penaltyPresent;
        copy.stopStrings = new ArrayList<>(stopStrings);
        copy.useChatTemplate = useChatTemplate;
        return copy;
    }

    /** Maximum generated tokens; {@code -1} means unlimited (until EOS/context full). */
    public GenerationOptions maxTokens(int maxTokens) {
        this.maxTokens = maxTokens;
        return this;
    }

    public int maxTokens() {
        return maxTokens;
    }

    public GenerationOptions temperature(float temperature) {
        this.temperature = temperature;
        return this;
    }

    public float temperature() {
        return temperature;
    }

    public GenerationOptions topK(int topK) {
        this.topK = topK;
        return this;
    }

    public int topK() {
        return topK;
    }

    public GenerationOptions topP(float topP) {
        this.topP = topP;
        return this;
    }

    public GenerationOptions topP(float topP, int minKeep) {
        this.topP = topP;
        this.topPMinKeep = minKeep;
        return this;
    }

    public float topP() {
        return topP;
    }

    public int topPMinKeep() {
        return topPMinKeep;
    }

    public GenerationOptions minP(float minP) {
        this.minP = minP;
        return this;
    }

    public GenerationOptions minP(float minP, int minKeep) {
        this.minP = minP;
        this.minPMinKeep = minKeep;
        return this;
    }

    public float minP() {
        return minP;
    }

    public int minPMinKeep() {
        return minPMinKeep;
    }

    /** Force deterministic greedy sampling, ignoring temperature/top-k/top-p. */
    public GenerationOptions greedy(boolean greedy) {
        this.greedy = greedy;
        return this;
    }

    public boolean greedy() {
        return greedy;
    }

    /** Fixed RNG seed for reproducible sampling; negative uses a random seed. */
    public GenerationOptions seed(long seed) {
        this.seed = seed;
        return this;
    }

    public long seed() {
        return seed;
    }

    /**
     * Repetition/frequency/presence penalties. Pass repeat=1, freq=0, present=0 to disable.
     */
    public GenerationOptions penalties(int lastN, float repeat, float freq, float present) {
        this.penaltyLastN = lastN;
        this.penaltyRepeat = repeat;
        this.penaltyFreq = freq;
        this.penaltyPresent = present;
        return this;
    }

    public int penaltyLastN() {
        return penaltyLastN;
    }

    public float penaltyRepeat() {
        return penaltyRepeat;
    }

    public float penaltyFreq() {
        return penaltyFreq;
    }

    public float penaltyPresent() {
        return penaltyPresent;
    }

    public GenerationOptions stopStrings(List<String> stopStrings) {
        this.stopStrings = stopStrings == null ? Collections.emptyList() : new ArrayList<>(stopStrings);
        return this;
    }

    public GenerationOptions stopStrings(String... stopStrings) {
        List<String> list = new ArrayList<>();
        if (stopStrings != null) {
            for (String s : stopStrings) {
                if (s != null && !s.isEmpty()) list.add(s);
            }
        }
        this.stopStrings = list;
        return this;
    }

    public List<String> stopStrings() {
        return Collections.unmodifiableList(stopStrings);
    }

    /**
     * Whether to apply the model's built-in chat template for chat requests.
     * If the model has no chat template, a simple plain-text transcript is used.
     */
    public GenerationOptions useChatTemplate(boolean useChatTemplate) {
        this.useChatTemplate = useChatTemplate;
        return this;
    }

    public boolean useChatTemplate() {
        return useChatTemplate;
    }
}
