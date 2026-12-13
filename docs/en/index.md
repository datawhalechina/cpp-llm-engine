---
layout: home

hero:
  name: cpp-llm-engine
  text: Build a C++ LLM Inference Engine
  tagline: From the first runnable baseline to a verifiable inference pipeline
  actions:
    - theme: brand
      text: Start with Chapter00
      link: /en/chapter00_quickstart/intro
    - theme: alt
      text: Choose a reading path
      link: /en/guide

features:
  - title: Learn on CPU
    details: Follow model loading, tensors, operators, generation, cache, scheduling, and serving on a local machine.
  - title: Extend to one GPU
    details: Use optional CUDA implementations to study device memory, kernels, batching, and performance trade-offs.
  - title: Compare model architectures
    details: Study dense models, mixture-of-experts models, and image-text input through their effects on the inference engine.
---

## About the Tutorial

Build a single-machine LLM inference service in C++, starting from a real TinyLlama baseline. Each stage connects a principle to runnable code and checks its behavior with tests, reference results, or performance measurements.

Start with the [Chapter00 walkthrough](./chapter00_quickstart/intro.md) in English, covering the environment, model download, and first inference. The [reading guide](./guide.md), Chapter01-06 overviews, and selected [Foundation](./foundation/intro.md) and [reference](./reference/README.md) pages are also available in English. Links marked **(Chinese)** open material that is currently provided in Chinese.

Source code and tests are shared by both languages. Visit the [GitHub repository](https://github.com/datawhalechina/cpp-llm-engine) to explore the implementation or report a problem.
