---
layout: home

hero:
  name: 从零构建 C++ LLM 推理引擎
  text: cpp-llm-engine
  tagline: 从 GGUF、张量、解码器到 K/V Cache、调度与推理服务
  actions:
    - theme: brand
      text: 开始 Chapter00
      link: /chapter00_quickstart/intro
    - theme: alt
      text: 选择学习路线
      link: /guides/README
    - theme: alt
      text: English entry
      link: /en/README

features:
  - title: 中文主线
    details: 先把主线讲清楚，再用英文入口和术语表照顾非中文母语学习者。
  - title: 工程化入门
    details: 从 Foundation 到 Chapter10，依次连接权重、计算、生成运行时、调度和服务。
  - title: 可验证主线
    details: 用单元测试、基准结果、性能基准和性能剖析验证每个阶段的产物。
---

## 这是什么

这是一个中文优先的 C++ LLM 推理教程，最终目标是构建可以替换加载器、计算后端、K/V Cache、调度器和传输层的单机 DIY 推理服务框架。
如果你想先选择 CPU、GPU 或多模态路线，先看[学习与复现指南](/guides/README)；如果你想直接开始主线，从 [Chapter00](/chapter00_quickstart/intro) 进入。完整章节命令和验证层级见[仓库使用说明](https://github.com/datawhalechina/cpp-llm-engine/blob/main/USAGE.md)。

## 教程主线

从真实模型基线开始，逐章连接模型加载、计算、生成、缓存、调度和服务。点击章节名称先读导读，再从“代码与运行”查看代码架构、源码位置、运行命令和测试；代码入口会打开 GitHub。需要补充 C++ 与工程基础时，先按需学习 Foundation。

| 章节与正文 | 学习内容 | 代码与运行 |
| --- | --- | --- |
| [Foundation：工程基础](/foundation/intro) | C++ 所有权、构建、测试与基础练习 | [练习说明](https://github.com/datawhalechina/cpp-llm-engine/blob/main/exercises/foundation/README.md) |
| [Chapter00：快速开始](/chapter00_quickstart/intro) | 环境准备与真实模型推理基线 | [代码说明](https://github.com/datawhalechina/cpp-llm-engine/blob/main/code/chapter00_quickstart/README.md) |
| [Chapter01：模型加载](/chapter01_tensor_loader/intro) | 模型文件、分词器与权重加载 | [代码说明](https://github.com/datawhalechina/cpp-llm-engine/blob/main/code/chapter01_tensor_loader/README.md) |
| [Chapter02：张量](/chapter02_tensor_ops/intro) | 张量形状、视图与内存管理 | [代码说明](https://github.com/datawhalechina/cpp-llm-engine/blob/main/code/chapter02_tensor_ops/README.md) |
| [Chapter03：算子与后端](/chapter03_matmul/intro) | 矩阵乘法、算子接口与计算后端 | [代码说明](https://github.com/datawhalechina/cpp-llm-engine/blob/main/code/chapter03_matmul/README.md) |
| [Chapter04：解码器](/chapter04_attention/intro) | Attention、前馈网络与 Decoder | [代码说明](https://github.com/datawhalechina/cpp-llm-engine/blob/main/code/chapter04_attention/README.md) |
| [Chapter05：量化](/chapter05_quantization/intro) | 量化格式、反量化与量化计算 | [代码说明](https://github.com/datawhalechina/cpp-llm-engine/blob/main/code/chapter05_quantization/README.md) |
| [Chapter06：生成运行时](/chapter06_generation/next/intro) | 请求状态、预填充、解码与采样 | [代码说明](https://github.com/datawhalechina/cpp-llm-engine/blob/main/code/chapter06_generation/README.md) |
| [Chapter07：缓存](/chapter07_kv_cache/next/intro) | 分页 K/V、共享前缀与资源管理 | [代码说明](https://github.com/datawhalechina/cpp-llm-engine/blob/main/code/chapter07_kv_cache/README.md) |
| [Chapter08：调度](/chapter08_scheduling/next/intro) | 调度与批处理 | [代码说明](https://github.com/datawhalechina/cpp-llm-engine/blob/main/code/chapter08_scheduling/README.md) |
| [Chapter09：性能](/chapter09_performance/next/intro) | 性能证据、瓶颈归因与优化决策 | [代码说明](https://github.com/datawhalechina/cpp-llm-engine/blob/main/code/chapter09_performance/README.md) |
| [Chapter10：推理服务](/chapter10_serving/next/intro) | 服务核心、HTTP/SSE 与资源释放 | [代码说明](https://github.com/datawhalechina/cpp-llm-engine/blob/main/code/chapter10_serving/README.md) |

学习过程中可按需查阅：

- [学习指南（Guides）](/guides/README)：选择 CPU、GPU 或多模态学习路线，准备运行环境。
- [参考资料（Reference）](/reference/README)：查阅系统架构、模型支持、术语、公式和实验资产。

想先看训练框架、推理引擎和服务怎样分工，可以直接进[系统与执行架构](/reference/architecture)。

## 你会看到什么

- `foundation` 到 `chapter10_serving` 的主线
- 训练框架、推理框架和本教程的对照层
- 术语表、公式表和跨章节资产表
- 图示、表格、代码入口和验证结果

## 适合谁

- 想从零看懂推理引擎的人
- 想理解生成运行时、K/V Cache 和性能证据链的人
- 想把教程内容迁移到自己项目里的人
