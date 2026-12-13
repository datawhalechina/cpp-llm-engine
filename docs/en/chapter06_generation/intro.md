# Chapter 06: Single-Request Generation

Turn model forward calls into a generation loop. Prefill processes the prompt, decode extends the sequence, sampling chooses output tokens, and request state records progress and the reason for stopping.

## Topics

- Request data, model executors, and per-request contexts.
- Prefill/decode positions, token history, and single-request K/V.
- Sampling, stop conditions, cancellation, timeouts, and failures.
- Streaming callbacks and the order in which tokens and state are committed.
- A shared generation loop for CPU, CUDA, and image-text inputs.

Read the [chapter walkthrough (Chinese)](/chapter06_generation/README) and [code README (Chinese)](https://github.com/datawhalechina/cpp-llm-engine/blob/main/code/chapter06_generation/README.md). Continue with [Chapter07: K/V Cache (Chinese)](/chapter07_kv_cache/README) for paged storage and shared prefixes; Chapter08 adds scheduling and Chapter10 adds the service layer.
