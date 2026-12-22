package llamacpp.internal.engine;

import io.gravitee.llama.cpp.ConversationState;
import io.gravitee.llama.cpp.DefaultLlamaIterator;
import io.gravitee.llama.cpp.LlamaChatMessage;
import io.gravitee.llama.cpp.LlamaChatMessages;
import io.gravitee.llama.cpp.LlamaContext;
import io.gravitee.llama.cpp.LlamaContextParams;
import io.gravitee.llama.cpp.LlamaEmbedder;
import io.gravitee.llama.cpp.LlamaModel;
import io.gravitee.llama.cpp.LlamaModelParams;
import io.gravitee.llama.cpp.LlamaOutput;
import io.gravitee.llama.cpp.LlamaRuntime;
import io.gravitee.llama.cpp.LlamaSampler;
import io.gravitee.llama.cpp.LlamaTemplate;
import io.gravitee.llama.cpp.LlamaTokenizer;
import io.gravitee.llama.cpp.LlamaVocab;
import io.gravitee.llama.cpp.Role;
import io.gravitee.llama.cpp.nativelib.LlamaLibLoader;
import llamacpp.api.ChatMessage;
import llamacpp.api.FinishReason;
import llamacpp.api.GenerationOptions;
import llamacpp.api.GenerationResult;
import llamacpp.api.LlamaException;
import llamacpp.api.ModelInfo;
import llamacpp.api.ModelOptions;
import llamacpp.internal.Engine;

import java.lang.foreign.Arena;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.concurrent.ThreadLocalRandom;
import java.util.function.Consumer;

/**
 * llamaj.cpp backed engine. This class directly references {@code java.lang.foreign}
 * and llamaj.cpp classes, so it must only be loaded on a Java 25+ JVM.
 *
 * <p>All methods are called from the single worker thread owned by {@code LlamaService}.
 */
public final class Java25Engine implements Engine {
    private final String nativeLibDir;
    private final Map<String, LoadedModel> models = new LinkedHashMap<>();
    private boolean initialized;
    private boolean closed;

    public Java25Engine(String nativeLibDir) {
        if (nativeLibDir == null || nativeLibDir.isBlank()) {
            throw new IllegalArgumentException("nativeLibDir must not be blank");
        }
        this.nativeLibDir = Path.of(nativeLibDir).toAbsolutePath().normalize().toString();
    }

    @Override
    public void init() {
        if (closed) {
            throw new LlamaException("Engine has been closed.");
        }
        if (initialized) {
            return;
        }
        try {
            String loadedPath = LlamaLibLoader.load(nativeLibDir);
            LlamaRuntime.llama_backend_init();
            try (Arena arena = Arena.ofConfined()) {
                LlamaRuntime.ggml_backend_load_all_from_path(arena, loadedPath);
            }
            initialized = true;
        } catch (Throwable t) {
            throw wrap("Failed to initialize llama.cpp runtime from " + nativeLibDir, t);
        }
    }

    @Override
    public ModelInfo loadModel(String id, String modelPath, ModelOptions options) {
        ensureInitialized();
        Path path = Path.of(modelPath).toAbsolutePath().normalize();
        if (!Files.isRegularFile(path)) {
            throw new LlamaException("Model file does not exist: " + path);
        }

        // Free any previous model registered under this id first.
        LoadedModel previous = models.remove(id);
        if (previous != null) {
            try {
                previous.model.free();
            } catch (Throwable ignored) {
            }
        }

        LlamaModel model = null;
        try {
            ModelInfo info;
            try (Arena arena = Arena.ofConfined()) {
                LlamaModelParams params = new LlamaModelParams(arena)
                        .nGpuLayers(Math.max(0, options.gpuLayers()))
                        .useMmap(options.useMmap())
                        .useMlock(options.useMlock());
                model = new LlamaModel(arena, path, params);
                String description = model.desc(arena);
                info = new ModelInfo(
                        id,
                        path.toString(),
                        description == null ? "" : description,
                        model.nCtxTrain(),
                        model.nEmbdOut()
                );
            }
            models.put(id, new LoadedModel(model, options.copy()));
            return info;
        } catch (Throwable t) {
            if (model != null) {
                try {
                    model.free();
                } catch (Throwable ignored) {
                }
            }
            throw wrap("Failed to load model '" + id + "' from " + path, t);
        }
    }

    @Override
    public void unloadModel(String id) {
        LoadedModel removed = models.remove(id);
        if (removed != null) {
            removed.model.free();
        }
    }

    @Override
    public void unloadAllModels() {
        for (LoadedModel loaded : new ArrayList<>(models.values())) {
            try {
                loaded.model.free();
            } catch (Throwable ignored) {
            }
        }
        models.clear();
    }

    @Override
    public GenerationResult chat(String modelId, List<ChatMessage> messages, GenerationOptions options,
                                 Consumer<String> onChunk) {
        ensureInitialized();
        LoadedModel loaded = requireModel(modelId);
        long started = System.nanoTime();

        String prompt;
        try (Arena promptArena = Arena.ofConfined()) {
            prompt = buildChatPrompt(promptArena, loaded.model, messages, options, loaded.options.contextSize());
        }
        GenerationResult result = generate(modelId, loaded, prompt, options, onChunk, started);
        return result;
    }

    @Override
    public GenerationResult complete(String modelId, String prompt, GenerationOptions options,
                                     Consumer<String> onChunk) {
        ensureInitialized();
        LoadedModel loaded = requireModel(modelId);
        long started = System.nanoTime();
        return generate(modelId, loaded, prompt, options, onChunk, started);
    }

    @Override
    public List<float[]> embedAll(String modelId, List<String> texts) {
        ensureInitialized();
        LoadedModel loaded = requireModel(modelId);
        ModelOptions options = loaded.options;
        int nCtx = Math.max(1, options.contextSize());
        int nBatch = Math.max(1, Math.min(options.batchSize(), nCtx));
        try (Arena arena = Arena.ofConfined()) {
            LlamaEmbedder.Options embedOptions = LlamaEmbedder.Options.defaults()
                    .withNCtx(nCtx)
                    .withNBatch(nBatch);
            LlamaEmbedder embedder = new LlamaEmbedder(arena, loaded.model, embedOptions);
            try {
                List<float[]> vectors = embedder.embedAll(texts);
                List<float[]> copy = new ArrayList<>(vectors.size());
                for (float[] vector : vectors) {
                    copy.add(vector == null ? new float[0] : vector.clone());
                }
                return copy;
            } finally {
                try {
                    embedder.free();
                } catch (Throwable ignored) {
                }
            }
        } catch (Throwable t) {
            throw wrap("Embedding generation failed for model '" + modelId + "'", t);
        }
    }

    @Override
    public void close() {
        if (closed) {
            return;
        }
        closed = true;
        unloadAllModels();
        if (initialized) {
            initialized = false;
            try {
                LlamaRuntime.llama_backend_free();
            } catch (Throwable ignored) {
            }
        }
    }

    // ---------------------------------------------------------------------
    // Internals
    // ---------------------------------------------------------------------

    private GenerationResult generate(String modelId, LoadedModel loaded, String prompt,
                                      GenerationOptions options, Consumer<String> onChunk, long started) {
        ModelOptions modelOptions = loaded.options;
        int nCtx = Math.max(1, modelOptions.contextSize());
        int nBatch = Math.max(1, Math.min(modelOptions.batchSize(), nCtx));
        int nUBatch = Math.max(1, Math.min(Math.max(1, modelOptions.microBatchSize()), nBatch));
        int threads = modelOptions.threads() > 0
                ? modelOptions.threads()
                : Math.max(1, Runtime.getRuntime().availableProcessors());

        try (Arena arena = Arena.ofConfined()) {
            LlamaContext context = null;
            LlamaSampler sampler = null;
            try {
                LlamaContextParams contextParams = new LlamaContextParams(arena)
                        .nCtx(nCtx)
                        .nBatch(nBatch)
                        .nUBatch(nUBatch)
                        .nThreads(threads)
                        .nThreadsBatch(threads);

                context = new LlamaContext(arena, loaded.model, contextParams);
                LlamaVocab vocab = new LlamaVocab(loaded.model);
                LlamaTokenizer tokenizer = new LlamaTokenizer(vocab, context);
                sampler = buildSampler(arena, vocab, options);

                int maxTokens = options.maxTokens();
                if (maxTokens < 0) {
                    maxTokens = -1;
                }

                ConversationState state = ConversationState
                        .create(arena, context, tokenizer, sampler)
                        .setMaxTokens(maxTokens)
                        .setStopStrings(options.stopStrings())
                        .initialize(prompt);

                StringBuilder output = new StringBuilder();
                try (DefaultLlamaIterator iterator = new DefaultLlamaIterator(state)) {
                    while (iterator.hasNext()) {
                        LlamaOutput chunk = iterator.next();
                        if (chunk == null) {
                            continue;
                        }
                        String text = chunk.text();
                        if (text != null && !text.isEmpty()) {
                            output.append(text);
                            if (onChunk != null) {
                                onChunk.accept(text);
                            }
                        }
                    }
                }

                long duration = System.nanoTime() - started;
                int promptTokens = Math.max(0, state.getInputTokens());
                int generatedTokens = Math.max(0, state.getAnswerTokens());
                return new GenerationResult(
                        output.toString(),
                        mapFinishReason(state.getFinishReason()),
                        promptTokens,
                        generatedTokens,
                        duration
                );
            } finally {
                if (sampler != null) {
                    try {
                        sampler.free();
                    } catch (Throwable ignored) {
                    }
                }
                if (context != null) {
                    try {
                        context.free();
                    } catch (Throwable ignored) {
                    }
                }
            }
        } catch (Throwable t) {
            throw wrap("Generation failed for model '" + modelId + "'", t);
        }
    }

    private static LlamaSampler buildSampler(Arena arena, LlamaVocab vocab, GenerationOptions options) {
        LlamaSampler sampler = new LlamaSampler(arena);
        int seed = options.seed() < 0
                ? ThreadLocalRandom.current().nextInt()
                : (int) options.seed();

        if (options.greedy() || options.temperature() <= 0f) {
            sampler.greedy();
            return sampler;
        }

        sampler.temperature(options.temperature());
        if (options.topK() > 0) {
            sampler.topK(options.topK());
        }
        if (options.topP() > 0f && options.topP() < 1f) {
            sampler.topP(options.topP(), Math.max(1, options.topPMinKeep()));
        }
        if (options.minP() > 0f) {
            sampler.minP(options.minP(), Math.max(1, options.minPMinKeep()));
        }
        if (options.penaltyLastN() > 0
                && (options.penaltyRepeat() != 1f
                || options.penaltyFreq() != 0f
                || options.penaltyPresent() != 0f)) {
            sampler.penalties(
                    vocab,
                    options.penaltyLastN(),
                    options.penaltyRepeat(),
                    options.penaltyFreq(),
                    options.penaltyPresent()
            );
        }
        sampler.seed(seed);
        return sampler;
    }

    private static String buildChatPrompt(Arena arena, LlamaModel model, List<ChatMessage> messages,
                                          GenerationOptions options, int contextSize) {
        if (options.useChatTemplate()) {
            try {
                LlamaTemplate template = new LlamaTemplate(model);
                if (template.templateString() != null) {
                    List<LlamaChatMessage> llamaMessages = new ArrayList<>(messages.size());
                    for (ChatMessage message : messages) {
                        llamaMessages.add(new LlamaChatMessage(arena, toLlamaRole(message.role()), message.content()));
                    }
                    LlamaChatMessages chatMessages = new LlamaChatMessages(arena, llamaMessages);
                    String rendered = template.applyTemplate(arena, chatMessages, Math.max(256, contextSize));
                    if (rendered != null) {
                        return rendered;
                    }
                }
            } catch (Throwable t) {
                System.err.println("[llamacpp] Chat template failed, using plain transcript: " + t);
            }
        }
        return plainTranscript(messages);
    }

    private static Role toLlamaRole(llamacpp.api.ChatRole role) {
        return switch (role) {
            case SYSTEM -> Role.SYSTEM;
            case USER -> Role.USER;
            case ASSISTANT -> Role.ASSISTANT;
        };
    }

    private static String plainTranscript(List<ChatMessage> messages) {
        StringBuilder sb = new StringBuilder();
        for (ChatMessage message : messages) {
            String label = switch (message.role()) {
                case SYSTEM -> "System";
                case USER -> "User";
                case ASSISTANT -> "Assistant";
            };
            sb.append(label).append(": ").append(message.content()).append('\n');
        }
        sb.append("Assistant:");
        return sb.toString();
    }

    private static FinishReason mapFinishReason(io.gravitee.llama.cpp.FinishReason reason) {
        if (reason == null) {
            return FinishReason.UNKNOWN;
        }
        return switch (reason) {
            case EOS -> FinishReason.EOS;
            case STOP -> FinishReason.STOP;
            case LENGTH -> FinishReason.LENGTH;
            case TOOL_CALL -> FinishReason.TOOL_CALL;
        };
    }

    private LoadedModel requireModel(String modelId) {
        LoadedModel loaded = models.get(modelId);
        if (loaded == null) {
            throw new LlamaException("Model '" + modelId + "' is not loaded. Call loadModel() first.");
        }
        return loaded;
    }

    private void ensureInitialized() {
        if (closed) {
            throw new LlamaException("Engine has been closed.");
        }
        if (!initialized) {
            init();
        }
    }

    private static LlamaException wrap(String message, Throwable t) {
        if (t instanceof LlamaException le) {
            return le;
        }
        if (t instanceof io.gravitee.llama.cpp.LlamaException le) {
            return new LlamaException(message + ": " + le.getMessage(), le);
        }
        String detail = t.getMessage();
        if (detail == null || detail.isBlank()) {
            detail = t.getClass().getSimpleName();
        }
        return new LlamaException(message + ": " + detail, t);
    }

    private record LoadedModel(LlamaModel model, ModelOptions options) {
    }
}
