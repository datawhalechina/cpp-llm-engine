# Chapter 01: Load Weights and Tokenize Input

Convert a model file into configuration and named weight tensors, and convert input text into token IDs. Small teaching files expose parsing failures before the same ideas are applied to real GGUF models.

## Topics

- Tensor names, shapes, types, byte ranges, and storage ownership.
- File parsing and validation before weights enter an operator.
- Tokenization, model metadata, and architecture-specific weight layouts.
- Separating host-side parsing from later device upload and model assembly.

Read the [chapter walkthrough (Chinese)](/chapter01_tensor_loader/README) for the explanations and the [code README (Chinese)](https://github.com/datawhalechina/cpp-llm-engine/blob/main/code/chapter01_tensor_loader/README.md) for implementation and tests. [Chapter02](../chapter02_tensor_ops/intro.md) then studies how views interpret shared storage.
