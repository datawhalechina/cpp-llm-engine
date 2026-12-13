# Reading Guide

Start with the CPU path, then add CUDA or multimodal input as needed. Read a chapter's overview and concept pages before opening its code, scripts, and tests.

## Start Here

1. Open [Chapter00](./chapter00_quickstart/intro.md) for the real TinyLlama baseline and its environment, model, and inference steps.
2. Use [Foundation](./foundation/intro.md) to revisit C++, CMake, testing, or CUDA concepts when needed.
3. Follow the chapter sequence below. Chapter00 includes its English walkthrough; the Chapter01-06 overviews link to their detailed Chinese walkthroughs and code READMEs.

| Stage | Chapters | Result |
| --- | --- | --- |
| Input and execution | [01](./chapter01_tensor_loader/intro.md), [02](./chapter02_tensor_ops/intro.md), [03](./chapter03_matmul/intro.md) | Model loading, tensor views, operators, and backends |
| Model and generation | [04](./chapter04_attention/intro.md), [05](./chapter05_quantization/intro.md), [06](./chapter06_generation/intro.md) | Decoder blocks, quantized Linear, sampling, and request state |
| Cache and scheduling | [07 (Chinese)](/chapter07_kv_cache/README), [08 (Chinese)](/chapter08_scheduling/README) | Paged K/V, shared prefixes, and request batches |
| Performance and serving | [09 (Chinese)](/chapter09_performance/README), [10 (Chinese)](/chapter10_serving/README) | Measurements, profiling, asynchronous service, and HTTP/SSE |

## Choose an Extension

| Path | Prerequisite | Entry |
| --- | --- | --- |
| CPU main line | C++17, CMake 3.20+, Git, Bash, and curl | [CPU plan (Chinese)](/guides/cpu_learning_plan) |
| GPU extension | A working CPU baseline, NVIDIA driver, and CUDA Toolkit | [CUDA plan (Chinese)](/guides/gpu_learning_plan) |
| Multimodal extension | Decoder and generation runtime basics | [Multimodal plan (Chinese)](/guides/multimodal_learning_plan) |

Use Linux or WSL2 Ubuntu on Windows. CPU chapters run without CUDA; the [CUDA setup guide (Chinese)](/guides/setup_cuda) covers the optional GPU environment.

## Code and Checks

Each chapter's code README lists its build commands, test entry points, and expected outputs. Start with its small CPU checks, then run real-model or CUDA checks when the required model and hardware are available. Cross-chapter plans are indexed under [Learning Guides](./guides/README.md); terms and framework comparisons are under [Reference](./reference/README.md).
