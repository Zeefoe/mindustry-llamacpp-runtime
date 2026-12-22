# Mindustry Llama.cpp Runtime

A desktop-only Mindustry **sloppy slopped** dependency mod that integrates
[`gravitee-io/llamaj.cpp`](https://github.com/gravitee-io/llamaj.cpp) (Java FFM bindings for
[`llama.cpp`](https://github.com/ggml-org/llama.cpp)) into the game.

Other Java mods depend on this mod to run in-process chat completions, streaming generation and
embeddings with local GGUF models. It also adds a small **Settings → Llama.cpp** configuration
page for the default model, native library directory and context/offload defaults.

## Requirements

- **Java 25 or newer** on desktop. `llamaj.cpp` uses the finalized Foreign Function & Memory API
  (`java.lang.foreign`) and requires Java 25. The mod's public API classes are compiled to Java 17
  bytecode so the mod still loads on Java 17 (where the runtime reports `Unavailable` and fails
  cleanly instead of throwing `UnsupportedClassVersionError`).
- Launch Mindustry with native access enabled to avoid restricted-method warnings:
  ```
  java --enable-native-access=ALL-UNNAMED -jar Mindustry.jar
  ```
- Desktop Linux x86_64 or macOS aarch64. Android is not supported.
- A user-provided llama.cpp native library directory (the native libraries are **not** bundled).
- A user-provided GGUF model file compatible with llama.cpp (an instruction/chat model for chat,
  an embedding model for embeddings).

## Native libraries

Place the llama.cpp shared libraries in one of these locations (checked in this order):

1. **Settings → Llama.cpp → Native library directory** (or `nativeLibPath` in `config.json`)
2. The `LLAMA_CPP_LIB_PATH` environment variable
3. `~/.llama.cpp`

On Linux this should include the soname-versioned libraries such as `libllama.so.N`,
`libggml*.so.N` and `libmtmd.so.N` (for example a llama.cpp `build/bin` directory). Backend
plugins (`libggml-cpu*.so`, `libggml-hip.so`, etc.) are loaded by
`ggml_backend_load_all_from_path`. For ROCm/CUDA/Vulkan builds, point the native library directory
at that build's `bin` directory and make sure the GPU runtime libraries are discoverable by the
dynamic linker (for example via the build's `RUNPATH` or `LD_LIBRARY_PATH`).

On macOS the directory should contain the llama.cpp `.dylib` files.

### ROCm/HIP note

A HIP build only contains kernels for the `AMDGPU_TARGETS` it was compiled for. If the GPU
architecture reported by `rocminfo` does not match the build, generation aborts with
`ROCm error: device kernel image is invalid` (for example a `gfx1030` build on an RX 6700 XT,
which reports `gfx1031`). Either rebuild llama.cpp for the GPU's architecture or export a matching
`HSA_OVERRIDE_GFX_VERSION` (for example `10.3.0` for `gfx1030`) in the environment that launches
Mindustry. Environment variables set only in an interactive shell (such as `~/.zshrc`) may not be
inherited when the game is launched from a desktop launcher such as Lutris; set it in the launcher's
script or game environment instead.

## Model setup

Open Mindustry's **Settings → Llama.cpp** category and set:

- **Default GGUF model path** — absolute path to a `.gguf` file. When set, the mod tries to load it
  under the id `default` asynchronously at startup. You can also call `loadModel` from another mod.
- **Native library directory** — see above.
- **Context size**, **Batch size**, **GPU offload layers**, **CPU threads** — defaults applied to
  models loaded afterwards. `0` GPU layers means CPU only; `0` threads means choose automatically.

The settings are persisted in the mod's config folder (`mods/mindustry-llamacpp-runtime/config.json`
under the Mindustry data directory). The page also has buttons to load the default model,
unload all models, reload the native runtime after changing paths, and reset defaults, plus a live
runtime status readout and a **Test chat prompt** box that streams a short reply from the loaded
`default` model with token/speed statistics.

## Building

Building requires JDK 25 (the Gradle build uses a Java 25 toolchain and targets Java 17 bytecode):

```sh
./gradlew jar
```

The mod jar is written to `build/libs/mindustry-llamacpp-runtime.jar`.

The `libs/llamaj.cpp-2.13.1-bindings.jar` compile/runtime dependency contains the llamaj.cpp
2.13.1 Java classes plus the generated FFM bindings for Linux x86_64 and macOS aarch64. It contains
no native libraries. To support another platform or a newer llamaj.cpp version, build llamaj.cpp
with the matching Maven profile (`mvn -DskipTests -P<profile> package`) and replace that jar; the
mod jar task repackages it into the final mod jar.

GitHub Actions builds the desktop jar with JDK 25 on pushes, pull requests and releases.

## Using this mod as a dependency

Compile your mod against
`build/libs/mindustry-llamacpp-runtime.jar` (for example `compileOnly(files("..."))`), add this
dependency to your `mod.hjson`:

```hjson
dependencies: ["mindustry-llamacpp-runtime"]
```

Then access the shared service from your mod's `init()` or later:

```java
import llamacpp.api.*;
import java.util.List;

public class MyMod extends Mod {
    @Override
    public void init() {
        LlamaService llm = Llamacpp.service();

        llm.loadModel(
                "default",
                "/home/user/models/my-model.gguf",
                ModelOptions.defaults().contextSize(4096).gpuLayers(0)
        ).thenCompose(info ->
                llm.chat(
                        "default",
                        List.of(
                                ChatMessage.system("You are a concise game assistant."),
                                ChatMessage.user("What should I build first?")
                        ),
                        GenerationOptions.defaults()
                                .maxTokens(128)
                                .temperature(0.7f),
                        chunk -> {
                            // Called on the llama.cpp worker thread.
                            // Use Core.app.post(...) before touching UI/game state.
                        }
                )
        ).whenComplete((result, error) -> Core.app.post(() -> {
            if (error != null) {
                Log.err(error);
            } else {
                Log.info(result.text());
            }
        }));
    }
}
```

### Threading model

All model loading, generation, embeddings and shutdown work runs on one daemon worker thread, so
calls never block Mindustry's render/game thread and native handles are never used concurrently.
Operations return `CompletableFuture`s. Streaming callbacks run on the worker thread; do not touch
UI from them directly. Never call `future.join()`/`future.get()` on the render thread. Requests
are serialized on the worker thread.

### Public API (`llamacpp.api`)

- `Llamacpp.service()` / `Llamacpp.status()` — access the installed `LlamaService`.
- `LlamaService`
  - `status()` — non-blocking `RuntimeStatus` snapshot (Java version, platform, native library and
    model path checks, loaded models, last error).
  - `config()` / `updateConfig(LlamaConfig)` — configuration snapshot used for subsequent loads.
  - `loadModel(id, path)` / `loadModel(id, path, ModelOptions)` — load or replace a model under an
    arbitrary id.
  - `loadDefaultModel()` — load the configured default path under id `"default"`.
  - `unloadModel(id)` / `unloadAllModels()` — free models.
  - `restart()` — unload models and close/recreate the native engine (use after changing the native
    library directory).
  - `chat(modelId, messages, GenerationOptions, onChunk)` — chat completion using the model's
    built-in chat template when available (falls back to a plain transcript).
  - `complete(modelId, prompt, GenerationOptions, onChunk)` — raw text completion without a chat
    template.
  - `embed(modelId, text)` / `embedAll(modelId, texts)` — raw (unnormalized) float embeddings from
    an embedding model.
  - `shutdown()` — free all native resources; called automatically via a JVM shutdown hook.
- `ChatMessage` / `ChatRole` — conversation messages (`system`, `user`, `assistant`).
- `GenerationOptions` — max tokens, temperature, top-k, top-p, min-p, greedy sampling, seed,
  penalties, stop strings and chat-template toggle.
- `GenerationResult` — text, `FinishReason`, prompt/generated token counts and duration
  (`tokensPerSecond()`).
- `ModelOptions` — context size, batch sizes, GPU layers, threads, mmap/mlock.
- `ModelInfo` — model id, path, llama.cpp description, training context size and embedding size.
- `RuntimeStatus` — `READY` / `WARN` / `UNAVAILABLE` diagnostics.
- `LlamaConfig` — the persisted path/context/offload settings.
- `LlamaException` — unchecked runtime error (also the cause of failed futures).

## Third-party components

- `llamaj.cpp` 2.13.1 — Apache License 2.0 (bindings compiled into the mod jar).
- `llama.cpp` — MIT License (native libraries are provided separately by the user).
