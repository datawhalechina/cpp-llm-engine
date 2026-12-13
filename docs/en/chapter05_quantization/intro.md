# Chapter 05: Weight Quantization and Linear Execution

Store weights with fewer bits, reconstruct approximate values during computation, and keep activations and outputs in floating point. This chapter connects quantized storage to Linear execution and explains the resulting numerical error.

## Topics

- Scaling, rounding, block formats, and the distinction between weight, activation, and K/V quantization.
- A teaching INT8 format followed by packed GGUF weights and dequantization.
- CPU, SIMD, and CUDA execution, including fused weight decoding and dot products.
- Elementwise error, logits comparison, and changes to generated token decisions.

Read the [chapter walkthrough (Chinese)](/chapter05_quantization/README) and [code README (Chinese)](https://github.com/datawhalechina/cpp-llm-engine/blob/main/code/chapter05_quantization/README.md). [Chapter06](../chapter06_generation/intro.md) calls the resulting model through a generation runtime.
