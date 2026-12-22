package llamacpp;

import arc.Core;
import arc.files.Fi;
import arc.scene.ui.Label;
import arc.scene.ui.Slider;
import arc.scene.ui.TextButton;
import arc.scene.ui.TextField;
import arc.scene.ui.layout.Scl;
import arc.scene.ui.layout.Table;
import arc.util.Align;
import arc.util.Log;
import arc.util.serialization.JsonReader;
import arc.util.serialization.JsonValue;
import arc.util.serialization.JsonWriter.OutputType;
import mindustry.Vars;
import mindustry.game.EventType.ClientLoadEvent;
import mindustry.mod.Mod;
import mindustry.ui.Styles;
import mindustry.ui.dialogs.SettingsMenuDialog.SettingsTable;
import mindustry.ui.dialogs.SettingsMenuDialog.SettingsTable.Setting;

import java.util.List;
import java.util.Locale;
import java.util.concurrent.CompletableFuture;
import java.util.function.Consumer;
import java.util.function.IntConsumer;
import java.util.function.IntFunction;

import llamacpp.api.ChatMessage;
import llamacpp.api.GenerationOptions;
import llamacpp.api.GenerationResult;
import llamacpp.api.Llamacpp;
import llamacpp.api.LlamaConfig;
import llamacpp.api.LlamaService;

/**
 * Mindustry mod entry point. Initializes the shared {@link LlamaService}, persists
 * configuration in the mod's config folder, and registers the client settings category.
 */
public class LlamaRuntimeMod extends Mod {
    private LlamaConfig config = LlamaConfig.defaults();
    private LlamaService service;
    private boolean settingsRegistered;

    // Test prompt state, accessed only on the render thread.
    private final StringBuilder testOutput = new StringBuilder();
    private String testPrompt = "";
    private String testStats = "";
    private boolean testGenerating;
    private Label testOutputLabel;

    @Override
    public void init() {
        config = loadConfig();

        service = new LlamaService(config);
        Llamacpp.install(service);

        Runtime.getRuntime().addShutdownHook(new Thread(service::shutdown, "llamacpp-shutdown"));

        String defaultModel = config.defaultModelPath();
        if (defaultModel != null && !defaultModel.isBlank()) {
            service.loadDefaultModel().whenComplete((info, error) -> {
                if (error != null) {
                    Log.warn("[llamacpp] Could not auto-load default model '@': @", defaultModel, rootMessage(error));
                } else if (info != null) {
                    Log.info("[llamacpp] Loaded default model '@' from @", info.id(), info.path());
                }
            });
        }

        if (Vars.ui != null && Vars.ui.settings != null) {
            registerSettings();
        }
        // Register late as well, in case the UI is not ready during init().
        arc.Events.on(ClientLoadEvent.class, e -> registerSettings());
    }

    private void registerSettings() {
        if (settingsRegistered || Vars.ui == null || Vars.ui.settings == null) {
            return;
        }
        settingsRegistered = true;
        Vars.ui.settings.addCategory("@settings.llamacpp", this::buildSettings);
    }

    private void buildSettings(SettingsTable table) {
        // Each row is a SettingsTable.Setting so Mindustry's search bar (and its
        // validation of unknown rows) works correctly.
        table.pref(new StatusSetting());
        table.pref(new ConfigTextSetting("llamacpp.modelPath", config.defaultModelPath(), value -> {
            config.defaultModelPath(value);
            applyConfig();
        }));
        table.pref(new ConfigTextSetting("llamacpp.nativeLibPath", config.nativeLibPath(), value -> {
            config.nativeLibPath(value);
            applyConfig();
        }));

        table.pref(new ConfigSliderSetting("llamacpp.contextSize", 512, 16384, 512,
                config.contextSize(), value -> value + "", value -> {
            config.contextSize(value);
            applyConfig();
        }));
        table.pref(new ConfigSliderSetting("llamacpp.batchSize", 64, 4096, 64,
                config.batchSize(), value -> value + "", value -> {
            config.batchSize(value);
            applyConfig();
        }));
        table.pref(new ConfigSliderSetting("llamacpp.gpuLayers", 0, 99, 1,
                config.gpuLayers(), value -> value == 0 ? "0 (CPU)" : value + "", value -> {
            config.gpuLayers(value);
            applyConfig();
        }));
        table.pref(new ConfigSliderSetting("llamacpp.threads", 0, 64, 1,
                config.threads(), value -> value == 0 ? "auto" : value + "", value -> {
            config.threads(value);
            applyConfig();
        }));

        table.pref(new ActionsSetting());
        table.pref(new TestPromptSetting());
        table.pref(new HintSetting());
    }

    private static float contentWidth() {
        return Math.max(360f, Math.min(520f, Core.graphics.getWidth() / 1.2f / Scl.scl(1f)));
    }

    /** Base class that maps a bundle key to the Setting title/description used by search. */
    private abstract class ConfigSetting extends Setting {
        ConfigSetting(String bundleKey) {
            super(bundleKey);
            title = Core.bundle.get(bundleKey, bundleKey);
            description = Core.bundle.getOrNull(bundleKey + ".desc");
        }
    }

    private class StatusSetting extends ConfigSetting {
        StatusSetting() {
            super("llamacpp.status");
            description = null;
        }

        @Override
        public void add(SettingsTable table) {
            Label status = new Label(statusText(), Styles.outlineLabel);
            status.setWrap(true);
            status.setAlignment(Align.left);
            long[] lastStatusUpdate = {0L};
            status.update(() -> {
                long now = System.nanoTime();
                if (lastStatusUpdate[0] == 0L || now - lastStatusUpdate[0] >= 500_000_000L) {
                    lastStatusUpdate[0] = now;
                    status.setText(statusText());
                }
            });
            table.add(status).width(contentWidth()).left().pad(6f);
            table.row();
        }
    }

    private class ConfigTextSetting extends ConfigSetting {
        private final String initial;
        private final Consumer<String> setter;

        ConfigTextSetting(String bundleKey, String initial, Consumer<String> setter) {
            super(bundleKey);
            this.initial = initial == null ? "" : initial;
            this.setter = setter;
        }

        @Override
        public void add(SettingsTable table) {
            Table row = new Table();
            row.add(new Label(Core.bundle.get(name, name), Styles.outlineLabel)).left().width(190f).padRight(8f);
            TextField field = new TextField(initial);
            field.setMaxLength(2048);
            field.changed(() -> setter.accept(field.getText()));
            row.add(field).width(300f).growX();
            addDesc(field);
            table.add(row).width(contentWidth()).left().pad(4f);
            table.row();
        }
    }

    private class ConfigSliderSetting extends ConfigSetting {
        private final int min;
        private final int max;
        private final int step;
        private final int initial;
        private final IntFunction<String> formatter;
        private final IntConsumer setter;

        ConfigSliderSetting(String bundleKey, int min, int max, int step, int initial,
                            IntFunction<String> formatter, IntConsumer setter) {
            super(bundleKey);
            this.min = min;
            this.max = max;
            this.step = step;
            this.initial = initial;
            this.formatter = formatter;
            this.setter = setter;
        }

        @Override
        public void add(SettingsTable table) {
            Table row = new Table();
            row.add(new Label(Core.bundle.get(name, name), Styles.outlineLabel)).left().width(190f).padRight(8f);

            Slider slider = new Slider(min, max, step, false);
            int clamped = Math.max(min, Math.min(max, initial));
            if (clamped % step != 0) {
                clamped = (clamped / step) * step;
            }
            slider.setValue(clamped, false);

            Label valueLabel = new Label(formatter.apply(clamped), Styles.outlineLabel);
            valueLabel.setAlignment(Align.right);

            slider.changed(() -> {
                int value = Math.round(slider.getValue());
                valueLabel.setText(formatter.apply(value));
                setter.accept(value);
            });

            row.add(slider).width(230f).padRight(6f);
            row.add(valueLabel).width(70f).right();
            addDesc(slider);
            table.add(row).width(contentWidth()).left().pad(4f);
            table.row();
        }
    }

    private class ActionsSetting extends ConfigSetting {
        ActionsSetting() {
            super("llamacpp.actions");
            description = null;
        }

        @Override
        public void add(SettingsTable table) {
            Table buttons = new Table();
            buttons.defaults().minWidth(150f).height(44f).pad(4f);
            buttons.button("@llamacpp.loadDefault", () -> {
                showInfo("llamacpp.loading");
                service.loadDefaultModel().whenComplete((info, error) -> Core.app.post(() -> {
                    if (error != null) {
                        showError(error);
                    } else {
                        showFaded("llamacpp.loaded", info == null ? "" : info.id());
                    }
                }));
            });
            buttons.button("@llamacpp.unloadAll", () -> {
                showInfo("llamacpp.unloading");
                service.unloadAllModels().whenComplete((ignored, error) -> Core.app.post(() -> {
                    if (error != null) {
                        showError(error);
                    } else {
                        showFaded("llamacpp.unloaded", "");
                    }
                }));
            });
            buttons.button("@llamacpp.reload", () -> {
                showInfo("llamacpp.reloading");
                service.updateConfig(config.copy());
                service.restart().thenCompose(ignored -> {
                    String path = config.defaultModelPath();
                    if (path == null || path.isBlank()) {
                        return CompletableFuture.completedFuture(null);
                    }
                    return service.loadDefaultModel();
                }).whenComplete((info, error) -> Core.app.post(() -> {
                    if (error != null) {
                        showError(error);
                    } else {
                        showFaded("llamacpp.reloaded", "");
                    }
                }));
            });
            buttons.button("@llamacpp.reset", () -> {
                config = LlamaConfig.defaults();
                applyConfig();
                table.rebuild();
            });
            table.add(buttons).width(contentWidth()).left().pad(6f);
            table.row();
        }
    }

    private class TestPromptSetting extends ConfigSetting {
        TestPromptSetting() {
            super("llamacpp.testPrompt");
        }

        @Override
        public void add(SettingsTable table) {
            Table body = new Table();
            body.left();

            TextField field = new TextField(testPrompt);
            field.setMessageText(Core.bundle.get("llamacpp.testPromptHint"));
            field.setMaxLength(4096);
            field.changed(() -> testPrompt = field.getText());
            addDesc(field);

            body.add(field).growX().height(44f).padRight(6f);

            TextButton generate = body.button("@llamacpp.generate", () -> runTestPrompt(field.getText()))
                    .height(44f).minWidth(140f).get();
            generate.update(() -> generate.setDisabled(testGenerating));

            Label output = new Label(safeLabelText(testOutputText()), Styles.outlineLabel);
            output.setWrap(true);
            output.setAlignment(Align.topLeft);
            testOutputLabel = output;

            table.add(body).width(contentWidth()).left().pad(4f);
            table.row();
            table.add(output).width(contentWidth()).left().pad(4f);
            table.row();
        }
    }

    private void runTestPrompt(String rawPrompt) {
        String prompt = rawPrompt == null ? "" : rawPrompt.trim();
        if (testGenerating) {
            return;
        }
        if (prompt.isEmpty()) {
            showInfo("llamacpp.testEmpty");
            return;
        }

        testGenerating = true;
        testOutput.setLength(0);
        testStats = "";
        refreshTestOutput();

        service.chat("default", List.of(ChatMessage.user(prompt)),
                GenerationOptions.defaults().maxTokens(256).temperature(0.7f),
                chunk -> Core.app.post(() -> {
                    if (chunk != null && !chunk.isEmpty()) {
                        testOutput.append(chunk);
                        refreshTestOutput();
                    }
                }))
                .whenComplete((result, error) -> Core.app.post(() -> {
                    testGenerating = false;
                    if (error != null) {
                        showError(error);
                        testStats = Core.bundle.get("llamacpp.testFailed");
                    } else if (result != null) {
                        testOutput.setLength(0);
                        if (result.text() != null) {
                            testOutput.append(result.text());
                        }
                        testStats = formatTestStats(result);
                    }
                    refreshTestOutput();
                }));
    }

    private String testOutputText() {
        StringBuilder display = new StringBuilder();
        if (testOutput.length() > 0) {
            display.append(testOutput);
        } else if (testGenerating) {
            display.append(Core.bundle.get("llamacpp.generating"));
        } else {
            display.append(Core.bundle.get("llamacpp.testIdle"));
        }
        if (testStats != null && !testStats.isEmpty()) {
            display.append("\n\n").append(testStats);
        }
        return display.toString();
    }

    private String formatTestStats(GenerationResult result) {
        double seconds = result.durationNanos() / 1_000_000_000d;
        return Core.bundle.format("llamacpp.testStats",
                result.finishReason() == null ? "UNKNOWN" : result.finishReason().name(),
                result.generatedTokens(),
                String.format(Locale.ROOT, "%.2f", seconds),
                String.format(Locale.ROOT, "%.1f", result.tokensPerSecond()));
    }

    private void refreshTestOutput() {
        if (testOutputLabel != null) {
            testOutputLabel.setText(safeLabelText(testOutputText()));
        }
    }

    /** Label.setText treats leading '@' or '$' as a bundle key; guard plain model output. */
    private static String safeLabelText(String text) {
        if (text != null && !text.isEmpty() && (text.charAt(0) == '@' || text.charAt(0) == '$')) {
            return "\u200B" + text;
        }
        return text;
    }

    private class HintSetting extends ConfigSetting {
        HintSetting() {
            super("llamacpp.help");
            description = null;
        }

        @Override
        public void add(SettingsTable table) {
            Label hint = new Label(Core.bundle.get("llamacpp.hint"), Styles.outlineLabel);
            hint.setWrap(true);
            table.add(hint).width(contentWidth()).left().pad(6f);
            table.row();
        }
    }

    private void applyConfig() {
        if (service != null) {
            service.updateConfig(config.copy());
        }
        saveConfig();
    }

    private String statusText() {
        return service == null ? "" : service.status().toDisplayString();
    }

    private void showInfo(String key) {
        Vars.ui.showInfoFade(Core.bundle.get(key));
    }

    private void showFaded(String key, String arg) {
        Vars.ui.showInfoFade(Core.bundle.format(key, arg));
    }

    private void showError(Throwable error) {
        Vars.ui.showErrorMessage(Core.bundle.format("llamacpp.error", rootMessage(error)));
    }

    private static String rootMessage(Throwable error) {
        Throwable current = error;
        if (current instanceof java.util.concurrent.CompletionException && current.getCause() != null) {
            current = current.getCause();
        }
        String fallback = "";
        while (current != null) {
            String message = current.getMessage();
            if (message != null && !message.isBlank()) {
                return message;
            }
            if (fallback.isEmpty()) {
                fallback = current.getClass().getSimpleName();
            }
            if (current.getCause() == current) {
                break;
            }
            current = current.getCause();
        }
        return fallback;
    }

    private LlamaConfig loadConfig() {
        LlamaConfig loaded = LlamaConfig.defaults();
        try {
            Fi file = getConfig();
            if (!file.exists()) {
                return loaded;
            }
            JsonValue root = new JsonReader().parse(file.readString());
            if (root == null || !root.isObject()) {
                return loaded;
            }
            loaded.defaultModelPath(root.getString("defaultModelPath", ""));
            loaded.nativeLibPath(root.getString("nativeLibPath", ""));
            loaded.contextSize(root.getInt("contextSize", 4096));
            loaded.batchSize(root.getInt("batchSize", 512));
            loaded.gpuLayers(root.getInt("gpuLayers", 0));
            loaded.threads(root.getInt("threads", 0));
        } catch (Throwable t) {
            Log.warn("[llamacpp] Failed to read config, using defaults: @", t.toString());
        }
        return loaded;
    }

    private void saveConfig() {
        try {
            JsonValue root = new JsonValue(JsonValue.ValueType.object);
            root.addChild("defaultModelPath", new JsonValue(config.defaultModelPath()));
            root.addChild("nativeLibPath", new JsonValue(config.nativeLibPath()));
            root.addChild("contextSize", new JsonValue((long) config.contextSize()));
            root.addChild("batchSize", new JsonValue((long) config.batchSize()));
            root.addChild("gpuLayers", new JsonValue((long) config.gpuLayers()));
            root.addChild("threads", new JsonValue((long) config.threads()));
            getConfig().writeString(root.prettyPrint(OutputType.json, 100), false);
        } catch (Throwable t) {
            Log.warn("[llamacpp] Failed to save config: @", t.toString());
        }
    }
}
