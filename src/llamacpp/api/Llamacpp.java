package llamacpp.api;

/**
 * Static entry point for dependent mods.
 *
 * <p>Declare the runtime mod as a dependency in your mod metadata:
 * <pre>{@code
 * dependencies: ["mindustry-llamacpp-runtime"]
 * }</pre>
 * Then access the service from your mod's {@code init()} or later:
 * <pre>{@code
 * LlamaService llm = Llamacpp.service();
 * llm.chat("default", messages, opts, chunk -> {}).thenAccept(result -> ...);
 * }</pre>
 */
public final class Llamacpp {
    /** Internal mod name other mods must list in their dependencies. */
    public static final String MOD_ID = "mindustry-llamacpp-runtime";

    private static volatile LlamaService service;

    private Llamacpp() {
    }

    /** Called by the runtime mod during initialization. Do not call from other mods. */
    public static void install(LlamaService instance) {
        service = instance;
    }

    /**
     * Returns the shared service instance.
     *
     * @throws IllegalStateException if the runtime mod has not initialized yet
     */
    public static LlamaService service() {
        LlamaService current = service;
        if (current == null) {
            throw new IllegalStateException(
                    "Llama.cpp runtime is not initialized. Ensure '" + MOD_ID + "' is installed, enabled, " +
                            "listed as a dependency, and access the service from init() or later.");
        }
        return current;
    }

    /** Convenience for {@code service().status()}. */
    public static RuntimeStatus status() {
        return service().status();
    }
}
