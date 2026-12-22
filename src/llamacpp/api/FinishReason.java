package llamacpp.api;

/** Why a generation stopped. */
public enum FinishReason {
    /** The model emitted an end-of-generation token. */
    EOS,
    /** A configured stop string was produced. */
    STOP,
    /** The max-token limit or the context window was reached. */
    LENGTH,
    /** A tool-call section completed. */
    TOOL_CALL,
    /** The engine did not report a reason. */
    UNKNOWN
}
