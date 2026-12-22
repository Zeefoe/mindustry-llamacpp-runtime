package llamacpp.api;

import java.lang.reflect.Constructor;
import java.lang.reflect.InvocationTargetException;
import java.lang.reflect.Modifier;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Collections;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.concurrent.CompletableFuture;
import java.util.concurrent.CompletionException;
import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.ExecutionException;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.RejectedExecutionException;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.stream.Stream;

import llamacpp.internal.Engine;

/**
 * Shared LLM service backed by llamaj.cpp.
 *
 * <p>All engine work (model loading, generation, embeddings, shutdown) runs on a single
 * background daemon thread, so calls never block Mindustry's render/game thread and native
 * llama.cpp handles are never accessed concurrently. Public operations return
 * {@link CompletableFuture}s; streaming callbacks are invoked on the worker thread — if you
 * touch UI from a callback, post back with {@code Core.app.post(...)}.
 *
 * <p>Never call {@code future.join()} or {@code future.get()} on the render/game thread.
 */
public final class LlamaService {
    private static final String ENGINE_CLASS = "llamacpp.internal.engine.Java25Engine";
    private static final long SHUTDOWN_WAIT_SECONDS = 10L;

    private final ExecutorService executor;
    private final Thread workerThread;
    private final AtomicBoolean shutdown = new AtomicBoolean(false);
    private final Map<String, ModelInfo> models = new ConcurrentHashMap<>();

    private volatile LlamaConfig config;
    private volatile String lastError;
    private volatile String engineNativeDir;

    // Only accessed from the single worker thread.
    private Engine engine;

    public LlamaService(LlamaConfig config) {
        this.config = (config == null ? LlamaConfig.defaults() : config).copy();
        final Thread[] created = new Thread[1];
        this.executor = Executors.newSingleThreadExecutor(r -> {
            Thread t = new Thread(r, "llamacpp-worker");
            t.setDaemon(true);
            created[0] = t;
            return t;
        });
        // Force creation of the worker thread now so we can recognize it later.
        try {
            executor.submit(() -> {
            }).get();
        } catch (Exception ignored) {
        }
        this.workerThread = created[0];
    }

    /** Returns a copy of the current configuration. */
    public LlamaConfig config() {
        return config.copy();
    }

    /**
     * Updates the configuration snapshot. Model path and default model options apply to
     * subsequent calls. If {@link LlamaConfig#nativeLibPath()} changed, call {@link #restart()}
     * to reload the native libraries (loaded models are unloaded).
     */
    public void updateConfig(LlamaConfig config) {
        if (config == null) throw new IllegalArgumentException("config");
        this.config = config.copy();
    }

    /** True after {@link #shutdown()} has been invoked. */
    public boolean isShutdown() {
        return shutdown.get();
    }

    /** Non-blocking snapshot of runtime diagnostics and loaded models. */
    public RuntimeStatus status() {
        LlamaConfig cfg = config;
        int feature = Runtime.version().feature();
        boolean javaOk = feature >= 25;
        String pkg = platformPackage();
        boolean bindingsPresent = pkg != null && hasResource(
                "io/gravitee/llama/cpp/" + pkg.replace('.', '/') + "/llama_h.class");
        boolean platformOk = pkg != null && bindingsPresent;
        String platformLabel = platformLabel();

        Path nativeDir = resolveNativeLibDir(cfg.nativeLibPath());
        boolean nativeDirOk = isUsableNativeDir(nativeDir);
        boolean nativeAccess = isNativeAccessEnabled();

        String configuredModel = cfg.defaultModelPath() == null ? "" : cfg.defaultModelPath().trim();
        boolean modelSet = !configuredModel.isEmpty();
        boolean modelExists = modelSet && Files.isRegularFile(Path.of(configuredModel));

        RuntimeStatus.Level level;
        String headline;
        if (!javaOk) {
            level = RuntimeStatus.Level.UNAVAILABLE;
            headline = "Unavailable: Java 25 or newer is required (running Java " + feature + ").";
        } else if (!platformOk) {
            level = RuntimeStatus.Level.UNAVAILABLE;
            headline = "Unavailable: no bundled llamaj.cpp bindings for " + platformLabel + ".";
        } else if (!nativeDirOk) {
            level = RuntimeStatus.Level.WARN;
            headline = "Ready after configuring native llama.cpp libraries.";
        } else if (!nativeAccess) {
            level = RuntimeStatus.Level.WARN;
            headline = "Ready (native access flag not enabled).";
        } else {
            level = RuntimeStatus.Level.READY;
            headline = "Ready.";
        }

        List<String> details = new ArrayList<>();
        details.add("Java: " + System.getProperty("java.version") + (javaOk ? " (OK)" : " (requires 25+)"));
        details.add("Platform: " + platformLabel + (platformOk ? " (supported)" : " (bundled bindings: Linux x86_64, macOS aarch64)"));
        details.add("Native libraries: " + nativeDir + (nativeDirOk ? " (found)" : " (not found — set Native library directory, LLAMA_CPP_LIB_PATH, or ~/.llama.cpp)"));
        details.add("Native access: " + (nativeAccess ? "enabled" : "not enabled (recommended: --enable-native-access=ALL-UNNAMED)"));
        details.add("Default model: " + (modelSet ? configuredModel + (modelExists ? " (found)" : " (missing)") : "not configured"));

        List<String> loadedIds = new ArrayList<>();
        if (models.isEmpty()) {
            details.add("Loaded models: none");
        } else {
            StringBuilder loaded = new StringBuilder();
            boolean first = true;
            for (String id : sortedModelIds()) {
                ModelInfo info = models.get(id);
                loadedIds.add(id);
                if (!first) loaded.append(", ");
                first = false;
                loaded.append(id);
                if (info != null) {
                    String path = info.path();
                    String name = path;
                    try {
                        Path fileName = Path.of(path).getFileName();
                        if (fileName != null) name = fileName.toString();
                    } catch (Exception ignored) {
                    }
                    loaded.append(" [").append(name).append("]");
                }
            }
            details.add("Loaded models: " + loaded);
        }
        String activeDir = engineNativeDir;
        if (activeDir != null && !activeDir.equals(nativeDir.toString())) {
            details.add("Active engine native dir: " + activeDir + " (click Reload runtime to apply)");
        }
        String err = lastError;
        if (err != null && !err.isBlank()) {
            details.add("Last error: " + truncate(err, 400));
        }

        return new RuntimeStatus(level, headline, details, nativeDir.toString(),
                modelSet ? configuredModel : "", loadedIds);
    }

    /**
     * Loads (or replaces) a model under the given id, using default model options derived
     * from the current {@link LlamaConfig}.
     */
    public CompletableFuture<ModelInfo> loadModel(String id, String modelPath) {
        return loadModel(id, modelPath, defaultModelOptions(config));
    }

    /** Loads (or replaces) a model under the given id with explicit options. */
    public CompletableFuture<ModelInfo> loadModel(String id, String modelPath, ModelOptions options) {
        ModelOptions snapshot = options == null ? defaultModelOptions(config) : options.copy();
        return submit(() -> {
            if (id == null || id.isBlank()) {
                throw new LlamaException("Model id must not be empty.");
            }
            if (modelPath == null || modelPath.isBlank()) {
                throw new LlamaException("Model path must not be empty.");
            }
            Engine active = ensureEngine();
            try {
                ModelInfo info = active.loadModel(id, modelPath, snapshot);
                models.put(id, info);
                return info;
            } catch (Throwable t) {
                // Engine frees any previous model with this id before loading the replacement.
                models.remove(id);
                throw t;
            }
        });
    }

    /** Loads the model configured in {@link LlamaConfig#defaultModelPath()} under id {@code "default"}. */
    public CompletableFuture<ModelInfo> loadDefaultModel() {
        LlamaConfig cfg = config;
        String path = cfg.defaultModelPath() == null ? "" : cfg.defaultModelPath().trim();
        if (path.isEmpty()) {
            return CompletableFuture.failedFuture(new LlamaException(
                    "No default model configured. Set 'Default GGUF model path' in Settings > Llama.cpp " +
                            "or call loadModel(id, path) directly."));
        }
        return loadModel("default", path, defaultModelOptions(cfg));
    }

    /** Unloads and frees the model with the given id, if loaded. */
    public CompletableFuture<Void> unloadModel(String id) {
        return submit(() -> {
            if (id == null || id.isBlank()) {
                throw new LlamaException("Model id must not be empty.");
            }
            if (engine != null) {
                engine.unloadModel(id);
            }
            models.remove(id);
            return null;
        });
    }

    /** Unloads and frees all loaded models. */
    public CompletableFuture<Void> unloadAllModels() {
        return submit(() -> {
            if (engine != null) {
                engine.unloadAllModels();
            }
            models.clear();
            return null;
        });
    }

    /**
     * Unloads all models, shuts down the native engine, and clears configuration for the
     * native library directory. The next operation lazily creates a fresh engine.
     */
    public CompletableFuture<Void> restart() {
        return submit(() -> {
            Engine active = engine;
            engine = null;
            engineNativeDir = null;
            models.clear();
            if (active != null) {
                try {
                    active.close();
                } catch (Throwable t) {
                    throw t;
                }
            }
            return null;
        });
    }

    /** Runs a chat completion using the model's chat template when available. */
    public CompletableFuture<GenerationResult> chat(
            String modelId,
            List<ChatMessage> messages,
            GenerationOptions options,
            java.util.function.Consumer<String> onChunk) {
        List<ChatMessage> snapshotMessages = messages == null ? null : List.copyOf(messages);
        GenerationOptions snapshotOptions = (options == null ? GenerationOptions.defaults() : options).copy();
        return submit(() -> {
            if (modelId == null || modelId.isBlank()) {
                throw new LlamaException("Model id must not be empty.");
            }
            if (snapshotMessages == null || snapshotMessages.isEmpty()) {
                throw new LlamaException("At least one chat message is required.");
            }
            return ensureEngine().chat(modelId, snapshotMessages, snapshotOptions, onChunk);
        });
    }

    /** Convenience overload for a single user message with default options. */
    public CompletableFuture<GenerationResult> chat(String modelId, String userMessage) {
        return chat(modelId, List.of(ChatMessage.user(userMessage)), GenerationOptions.defaults(), null);
    }

    /** Runs a raw text completion without applying a chat template. */
    public CompletableFuture<GenerationResult> complete(
            String modelId,
            String prompt,
            GenerationOptions options,
            java.util.function.Consumer<String> onChunk) {
        GenerationOptions snapshotOptions = (options == null ? GenerationOptions.defaults() : options).copy();
        return submit(() -> {
            if (modelId == null || modelId.isBlank()) {
                throw new LlamaException("Model id must not be empty.");
            }
            if (prompt == null) {
                throw new LlamaException("Prompt must not be null.");
            }
            return ensureEngine().complete(modelId, prompt, snapshotOptions, onChunk);
        });
    }

    /** Computes an embedding vector for one text. Returns an un-normalised {@code float[]}. */
    public CompletableFuture<float[]> embed(String modelId, String text) {
        return submit(() -> {
            if (modelId == null || modelId.isBlank()) {
                throw new LlamaException("Model id must not be empty.");
            }
            if (text == null) {
                throw new LlamaException("Text must not be null.");
            }
            return ensureEngine().embedAll(modelId, List.of(text)).get(0);
        });
    }

    /** Computes embedding vectors for multiple texts in input order. */
    public CompletableFuture<List<float[]>> embedAll(String modelId, List<String> texts) {
        List<String> snapshot = texts == null ? null : List.copyOf(texts);
        return submit(() -> {
            if (modelId == null || modelId.isBlank()) {
                throw new LlamaException("Model id must not be empty.");
            }
            if (snapshot == null || snapshot.isEmpty()) {
                throw new LlamaException("At least one text is required.");
            }
            return ensureEngine().embedAll(modelId, snapshot);
        });
    }

    /**
     * Shuts the service down, freeing native resources. Blocks for a bounded time while the
     * worker finishes cleanup. Safe to call more than once.
     */
    public void shutdown() {
        if (!shutdown.compareAndSet(false, true)) {
            return;
        }
        Runnable cleanup = () -> {
            Engine active = engine;
            engine = null;
            engineNativeDir = null;
            models.clear();
            if (active != null) {
                try {
                    active.close();
                } catch (Throwable t) {
                    System.err.println("[llamacpp] Error during shutdown: " + t);
                }
            }
        };

        if (Thread.currentThread() == workerThread) {
            cleanup.run();
            executor.shutdownNow();
            return;
        }

        CompletableFuture<Void> done = new CompletableFuture<>();
        try {
            executor.execute(() -> {
                try {
                    cleanup.run();
                } finally {
                    done.complete(null);
                }
            });
        } catch (RejectedExecutionException e) {
            done.complete(null);
        }
        try {
            done.get(SHUTDOWN_WAIT_SECONDS, TimeUnit.SECONDS);
        } catch (Exception ignored) {
        }
        executor.shutdownNow();
    }

    // ---------------------------------------------------------------------
    // Internals
    // ---------------------------------------------------------------------

    private <T> CompletableFuture<T> submit(TaskSupplier<T> task) {
        if (shutdown.get()) {
            return CompletableFuture.failedFuture(new LlamaException("Llama.cpp runtime has been shut down."));
        }
        try {
            return CompletableFuture.supplyAsync(() -> {
                lastError = null;
                try {
                    return task.get();
                } catch (Throwable t) {
                    LlamaException wrapped = toLlamaException(t);
                    lastError = wrapped.getMessage();
                    throw wrapped;
                }
            }, executor);
        } catch (RejectedExecutionException e) {
            return CompletableFuture.failedFuture(new LlamaException("Llama.cpp runtime has been shut down.", e));
        }
    }

    @FunctionalInterface
    private interface TaskSupplier<T> {
        T get() throws Exception;
    }

    private Engine ensureEngine() {
        if (engine != null) return engine;

        int feature = Runtime.version().feature();
        if (feature < 25) {
            throw new LlamaException("Java 25 or newer is required to run llamaj.cpp (running Java " + feature + "). " +
                    "Launch Mindustry with a Java 25 JVM and --enable-native-access=ALL-UNNAMED.");
        }
        String pkg = platformPackage();
        if (pkg == null || !hasResource("io/gravitee/llama/cpp/" + pkg.replace('.', '/') + "/llama_h.class")) {
            throw new LlamaException("No bundled llamaj.cpp bindings for platform " + platformLabel() +
                    ". Bundled bindings support Linux x86_64 and macOS aarch64.");
        }
        Path nativeDir = resolveNativeLibDir(config.nativeLibPath());
        if (!isUsableNativeDir(nativeDir)) {
            throw new LlamaException("Native llama.cpp libraries not found in '" + nativeDir +
                    "'. Put libllama/libggml shared libraries there, or set 'Native library directory' in " +
                    "Settings > Llama.cpp, the LLAMA_CPP_LIB_PATH environment variable, or use ~/.llama.cpp.");
        }

        try {
            Class<?> cls = Class.forName(ENGINE_CLASS, true, LlamaService.class.getClassLoader());
            Constructor<?> ctor = cls.getConstructor(String.class);
            if (!Modifier.isPublic(cls.getModifiers()) || !Modifier.isPublic(ctor.getModifiers())) {
                ctor.setAccessible(true);
            }
            Engine created = (Engine) ctor.newInstance(nativeDir.toString());
            created.init();
            engine = created;
            engineNativeDir = nativeDir.toString();
            return engine;
        } catch (InvocationTargetException e) {
            Throwable cause = e.getCause() == null ? e : e.getCause();
            throw toLlamaException(cause);
        } catch (Throwable t) {
            throw toLlamaException(t);
        }
    }

    private static LlamaException toLlamaException(Throwable t) {
        Throwable cur = t;
        for (int i = 0; i < 8 && cur != null; i++) {
            if (cur instanceof LlamaException le) return le;
            if (cur instanceof InvocationTargetException
                    || cur instanceof CompletionException
                    || cur instanceof ExecutionException) {
                Throwable next = cur.getCause();
                if (next == null || next == cur) break;
                cur = next;
            } else {
                break;
            }
        }
        Throwable root = cur == null ? t : cur;
        String message = root.getMessage();
        if (message == null || message.isBlank()) {
            message = root.getClass().getSimpleName();
        }
        return new LlamaException("llama.cpp operation failed: " + message, root);
    }

    private static ModelOptions defaultModelOptions(LlamaConfig cfg) {
        int context = Math.max(1, cfg.contextSize());
        int batch = Math.max(1, Math.min(cfg.batchSize(), context));
        return ModelOptions.defaults()
                .contextSize(context)
                .batchSize(batch)
                .microBatchSize(batch)
                .gpuLayers(Math.max(0, cfg.gpuLayers()))
                .threads(Math.max(0, cfg.threads()));
    }

    private List<String> sortedModelIds() {
        List<String> ids = new ArrayList<>(models.keySet());
        Collections.sort(ids);
        return ids;
    }

    private static Path resolveNativeLibDir(String configured) {
        if (configured != null && !configured.isBlank()) {
            return Path.of(configured.trim()).toAbsolutePath().normalize();
        }
        String env = System.getenv("LLAMA_CPP_LIB_PATH");
        if (env != null && !env.isBlank()) {
            return Path.of(env.trim()).toAbsolutePath().normalize();
        }
        return Path.of(System.getProperty("user.home", "."), ".llama.cpp").toAbsolutePath().normalize();
    }

    private static boolean isUsableNativeDir(Path dir) {
        if (dir == null || !Files.isDirectory(dir)) return false;
        try (Stream<Path> stream = Files.list(dir)) {
            return stream.anyMatch(p -> {
                String name = p.getFileName().toString().toLowerCase(Locale.ROOT);
                return (name.contains("llama") || name.contains("ggml")) &&
                        (name.contains(".so") || name.endsWith(".dylib") || name.endsWith(".dll"));
            });
        } catch (Exception e) {
            return false;
        }
    }

    private static String platformPackage() {
        String os = System.getProperty("os.name", "").toLowerCase(Locale.ROOT);
        String arch = System.getProperty("os.arch", "").toLowerCase(Locale.ROOT);
        if (os.contains("linux") && (arch.equals("amd64") || arch.equals("x86_64"))) {
            return "linux.x86_64";
        }
        if ((os.contains("mac") || os.contains("darwin")) && (arch.equals("aarch64") || arch.equals("arm64"))) {
            return "macosx.aarch64";
        }
        return null;
    }

    private static String platformLabel() {
        String os = System.getProperty("os.name", "unknown");
        String arch = System.getProperty("os.arch", "unknown");
        return os + " " + arch;
    }

    private static boolean hasResource(String path) {
        try {
            ClassLoader loader = LlamaService.class.getClassLoader();
            return loader != null && loader.getResource(path) != null;
        } catch (Throwable ignored) {
            return false;
        }
    }

    private static boolean isNativeAccessEnabled() {
        try {
            Object module = LlamaService.class.getModule();
            Object result = Module.class.getMethod("isNativeAccessEnabled").invoke(module);
            return Boolean.TRUE.equals(result);
        } catch (Throwable ignored) {
            return false;
        }
    }

    private static String truncate(String s, int max) {
        return s.length() <= max ? s : s.substring(0, max) + "...";
    }
}
