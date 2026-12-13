# Chapter 02: Tensor Views and Shared Storage

A shape, strides, and an offset describe how to read a block of data. Use CPU Float32 tensors to distinguish a view that reinterprets storage from an operation that copies data into a new layout.

## Topics

- Shared storage ownership and borrowed input/output views.
- Reshape, transpose, slicing, and element offsets.
- Contiguous copies and reusable temporary workspaces.
- Tests for indexing, aliasing, bounds, and state after failure.

Read the [chapter walkthrough (Chinese)](/chapter02_tensor_ops/README) and [code README (Chinese)](https://github.com/datawhalechina/cpp-llm-engine/blob/main/code/chapter02_tensor_ops/README.md). [Chapter03](../chapter03_matmul/intro.md) uses these layouts as inputs to matrix multiplication.
