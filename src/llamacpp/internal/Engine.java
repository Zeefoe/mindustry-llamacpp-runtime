package llamacpp.internal;

import llamacpp.api.ChatMessage;
import llamacpp.api.GenerationOptions;
import llamacpp.api.GenerationResult;
import llamacpp.api.ModelInfo;
import llamacpp.api.ModelOptions;

import java.util.List;
import java.util.function.Consumer;

/**
 * Internal engine SPI. Implementations must only be loaded on a JVM that supports
 * llama.cpp (javaj.cpp requires Java 25 and the FFM API). All calls are made on a
 * single worker thread owned by {@code LlamaService}.
 */
public interface Engine extends AutoCloseable {
    void init();

    ModelInfo loadModel(String id, String modelPath, ModelOptions options);

    void unloadModel(String id);

    void unloadAllModels();

    GenerationResult chat(String modelId, List<ChatMessage> messages, GenerationOptions options, Consumer<String> onChunk);

    GenerationResult complete(String modelId, String prompt, GenerationOptions options, Consumer<String> onChunk);

    List<float[]> embedAll(String modelId, List<String> texts);

    @Override
    void close();
}
