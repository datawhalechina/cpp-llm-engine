# Chapter 04: Decoder Blocks and Attention

Attention reads sequence information, the feed-forward network transforms each token's features, and normalization plus residual connections combine them into a decoder block. Start with a small teaching block before connecting real weights and per-request K/V history.

## Topics

- Q/K/V projections, causal masking, grouped-query attention, and historical tokens.
- LayerNorm and ReLU in the teaching block; RMSNorm and SwiGLU in real models.
- Routed and shared experts in mixture-of-experts feed-forward networks.
- Tiled attention, online Softmax, multi-head latent attention (MLA), and weight absorption.
- Shared model weights versus request-owned execution state.

Read the [chapter walkthrough (Chinese)](/chapter04_attention/README) and [code README (Chinese)](https://github.com/datawhalechina/cpp-llm-engine/blob/main/code/chapter04_attention/README.md). [Chapter05](../chapter05_quantization/intro.md) changes how Linear weights are stored and executed.
