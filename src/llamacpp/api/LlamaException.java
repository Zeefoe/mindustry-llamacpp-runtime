package llamacpp.api;

/** Unchecked exception thrown (or used as a future failure cause) by the runtime. */
public class LlamaException extends RuntimeException {
    public LlamaException(String message) {
        super(message);
    }

    public LlamaException(String message, Throwable cause) {
        super(message, cause);
    }
}
