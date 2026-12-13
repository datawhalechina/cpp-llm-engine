# Chapter 03: MatMul and Compute Backends

Matrix multiplication appears in attention projections and feed-forward networks. Start with a CPU triple loop to connect shapes, row-major addresses, and accumulation, then compare the same operation with its cuBLAS GPU backend.

## Topics

- Operator validation, backend selection, and kernel execution.
- Matrix-vector multiplication (GEMV), matrix-matrix multiplication (GEMM), and inference workloads.
- Row-major inputs, output writes, and the cuBLAS interface.
- Numerical comparison and operator fusion to reduce temporary storage and launches.

Read the [chapter walkthrough (Chinese)](/chapter03_matmul/README) and [code README (Chinese)](https://github.com/datawhalechina/cpp-llm-engine/blob/main/code/chapter03_matmul/README.md). Continue through [Chapter04](../chapter04_attention/intro.md), [Chapter05](../chapter05_quantization/intro.md), and [Chapter06](../chapter06_generation/intro.md) to connect decoder blocks, quantized weights, and generation.
