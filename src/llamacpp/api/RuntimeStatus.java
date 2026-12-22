package llamacpp.api;

import java.util.ArrayList;
import java.util.Collections;
import java.util.List;

/** Snapshot of runtime availability and configuration diagnostics. */
public record RuntimeStatus(
        Level level,
        String headline,
        List<String> details,
        String nativeLibDir,
        String configuredModelPath,
        List<String> loadedModels
) {
    public enum Level {
        READY,
        WARN,
        UNAVAILABLE
    }

    public RuntimeStatus {
        details = Collections.unmodifiableList(new ArrayList<>(details));
        loadedModels = Collections.unmodifiableList(new ArrayList<>(loadedModels));
    }

    /** True when the JVM and platform can run the bundled bindings. */
    public boolean available() {
        return level != Level.UNAVAILABLE;
    }

    public String toDisplayString() {
        StringBuilder sb = new StringBuilder(headline);
        for (String line : details) {
            sb.append('\n').append(line);
        }
        return sb.toString();
    }
}
