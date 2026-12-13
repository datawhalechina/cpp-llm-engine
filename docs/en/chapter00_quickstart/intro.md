# Chapter 00: Establish a Real Inference Baseline

Run TinyLlama with llama.cpp to see how a model file, tokenizer, and generation loop work together. The chapter prepares a local CPU baseline before you implement these components yourself.

![Chapter00 in the tutorial: tools, model preparation, and real inference](../../../source/assets/diagrams/en/chapter00-main.svg)

## Chapter Pages

| Page | What you learn |
| --- | --- |
| [00.1 Environment and build](./01_environment_and_build.md) | Prepare Linux/WSL2 tools and build the pinned llama.cpp revision |
| [00.2 Model preparation](./02_model_preparation.md) | Download and verify TinyLlama, then compare the learning goals of other model architectures |
| [00.3 First inference and troubleshooting](./03_first_inference.md) | Generate text, interpret timing output, and diagnose runtime failures |

Build commands and expected results are in the [code README (Chinese)](https://github.com/datawhalechina/cpp-llm-engine/blob/main/code/chapter00_quickstart/README.md). Continue with [Chapter01](../chapter01_tensor_loader/intro.md) to load model data in the tutorial's own C++ implementation.
