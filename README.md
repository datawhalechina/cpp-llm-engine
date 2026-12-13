# 从零构建 C++ LLM 推理引擎

`cpp-llm-engine`

从 GGUF、张量与解码器，到分页 K/V 缓存、调度与推理服务

_A Practical Tutorial for Building a C++ LLM Inference Engine_

[![CPU and docs CI](https://github.com/datawhalechina/cpp-llm-engine/actions/workflows/ci.yml/badge.svg)](https://github.com/datawhalechina/cpp-llm-engine/actions/workflows/ci.yml)

[在线阅读](https://datawhalechina.github.io/cpp-llm-engine/) · [English](https://datawhalechina.github.io/cpp-llm-engine/en/) · [学习与运行指南](USAGE.md)

这是一套以 C++ 实现为主线的中文推理引擎教程。你将从 TinyLlama 的真实推理开始，逐步实现模型加载、张量、算子、解码器、生成、缓存、调度和服务，搭建可以替换组件、验证优化效果的单机推理服务框架。

![cpp-llm-engine 教程主图](source/assets/diagrams/tutorial-concept-map.svg)

## 教程特点

- **CPU 可完整学习**：用 CPU 完成主线，再按需学习单张消费级 NVIDIA GPU 加速。
- **用模型差异理解引擎设计**：对照稠密解码器、专家混合（MoE）和多头潜在注意力（MLA），观察权重、计算和缓存怎样变化。
- **先理解原理，再学习优化**：先用 CPU 学习分页 K/V、连续批处理、前缀缓存和在线 Softmax，再进入 CUDA 执行。
- **亲手验证每一步**：用固定结果、组件测试、真实模型对照和性能实验检查实现，并与成熟框架对照。

## 快速开始

在 Linux/WSL2 中准备支持 C++17 的编译器、CMake 3.20+、Git 和 Bash；安装步骤见 [Chapter00 环境准备](source/chapter00_quickstart/01_environment_and_build.md)。C++ 基础较弱时，可按需学习 [Foundation](source/foundation/intro.md)。

<details>
<summary>展开运行步骤：环境检查 → 真实推理 → Chapter01 实现</summary>

以下命令从仓库根目录执行。

先检查构建环境与仓库入口：

```bash
bash code/chapter00_quickstart/run.sh
```

看到 CTest 全部通过后，按 Chapter00 [构建 llama.cpp](source/chapter00_quickstart/01_environment_and_build.md#构建-llama-cpp)、[准备 TinyLlama](source/chapter00_quickstart/02_model_preparation.md)，再运行真实推理：

```bash
bash code/chapter00_quickstart/run_real_inference.sh
```

终端显示生成文本和 `real inference passed`，表示外部模型基线运行成功。随后进入教程自己的模型加载实现：

```bash
bash code/chapter01_tensor_loader/run.sh
```

Chapter01 测试通过后，按[章节与运行入口](USAGE.md#章节与运行入口)继续 Chapter02–10。

</details>

## 教程框架

主线从模型输入推进到单机服务，CUDA 扩展执行后端，多模态扩展输入路径。先读各章正文，再进入代码说明；默认运行命令见 [USAGE.md](USAGE.md#章节与运行入口)。

| 章节正文 | 学习内容 | 代码与验证 |
| --- | --- | --- |
| [Foundation](source/foundation/intro.md) | C++ 与工程基础，按需补充 | [练习说明](exercises/foundation/README.md) |
| [Chapter00](source/chapter00_quickstart/README.md) | 环境与真实推理基线 | [代码说明](code/chapter00_quickstart/README.md) |
| [Chapter01](source/chapter01_tensor_loader/README.md) | 模型加载与分词器 | [代码说明](code/chapter01_tensor_loader/README.md) |
| [Chapter02](source/chapter02_tensor_ops/README.md) | 张量与内存 | [代码说明](code/chapter02_tensor_ops/README.md) |
| [Chapter03](source/chapter03_matmul/README.md) | 算子与计算后端 | [代码说明](code/chapter03_matmul/README.md) |
| [Chapter04](source/chapter04_attention/README.md) | 注意力与解码器 | [代码说明](code/chapter04_attention/README.md) |
| [Chapter05](source/chapter05_quantization/README.md) | 量化与反量化计算 | [代码说明](code/chapter05_quantization/README.md) |
| [Chapter06](source/chapter06_generation/README.md) | 生成运行时 | [代码说明](code/chapter06_generation/README.md) |
| [Chapter07](source/chapter07_kv_cache/README.md) | 分页缓存与共享前缀 | [代码说明](code/chapter07_kv_cache/README.md) |
| [Chapter08](source/chapter08_scheduling/README.md) | 调度与批处理 | [代码说明](code/chapter08_scheduling/README.md) |
| [Chapter09](source/chapter09_performance/README.md) | 性能测量与优化验证 | [代码说明](code/chapter09_performance/README.md) |
| [Chapter10](source/chapter10_serving/README.md) | HTTP/SSE 推理服务 | [代码说明](code/chapter10_serving/README.md) |
| [多模态扩展](source/extensions/multimodal/intro.md) | 图片输入、视觉编码与图文生成 | [代码说明](code/multimodal/README.md) |

### 推理策略

Chapter04–05 讲注意力与量化线性层，Chapter07–08 组织缓存与批处理。各章先验证计算结果和请求状态，Chapter09 再用性能测量与剖析判断优化是否有效。组件之间的关系见[教程架构](source/reference/architecture.md)。

![推理策略的输入输出、执行与验证](source/assets/diagrams/strategy-execution-path.svg)

<a id="当前可运行能力"></a>

### 模型适配

| 模型 | 架构差异带来的学习内容 |
| --- | --- |
| TinyLlama 1.1B | Llama 稠密解码器、22 个解码器块、GGUF 与分组查询注意力（GQA） |
| Qwen3-0.6B | Q/K 归一化、NeoX 旋转位置编码、非对称 Q/K/V 投影和共享输出层 |
| Qwen1.5-MoE-A2.7B | 60 选 4 专家路由、紧凑专家权重、共享专家和混合量化 |
| DeepSeek-V2-Lite | MLA、混合稠密/MoE 层、64 选 6 专家路由与共享专家 |
| SmolVLM-500M | 视觉编码器、投影层与视觉词元序列 |

各模型的 CPU/CUDA 支持范围、验证状态和运行入口见[模型能力与扩展顺序](source/reference/model_support.md)。

### 多模态扩展

纯文本经过分词和词元嵌入后进入语言解码器；图文输入先把图片转换为同宽度的视觉嵌入，再与文本嵌入组成统一序列。此后的预填充、逐词元解码、K/V Cache、调度和服务继续复用同一条推理主线。

![纯文本输入与图文输入的执行路径对比](source/assets/diagrams/text-vs-multimodal-input.svg)

## 继续学习

选择 CPU、GPU 或多模态路线，阅读[使用说明](USAGE.md)；查术语、公式、实验和框架资料，进入 [Reference](source/reference/README.md)；参与修改，阅读[贡献指南](CONTRIBUTING.md)。
