# 09.8 把教学证据链映射到生产框架

生产框架的性能工具同样需要明确负载、指标、阶段范围、原始结果和决策。本章先用统一证据结构完成可重复实验，再通过 `reference/ecosystem` 查找容易随版本变化的命令和源码入口。

## 对象映射

| 对照对象 | 重点观察 | 与本章的连接 |
| --- | --- | --- |
| llama.cpp | `llama-bench`、线程与后端参数、模型量化结果 | 单机 CPU/GPU 固定配置与重复测量 |
| vLLM | 离线吞吐、在线服务指标、调度与 Kernel Profiling | 负载、TTFT/ITL、批处理和服务负载 |
| SGLang | 前缀缓存、调度策略和服务 Benchmark | 缓存命中、调度变化与端到端结果 |
| TensorRT-LLM | 构建配置、Inflight Batching、CUDA/Nsight 证据 | GPU 构建身份、Kernel 和端到端分层 |
| DeepInfer | 推理阶段和硬件执行证据 | 将新后端放入相同正确性检查与 A/B 流程 |

## 四个框架的实验入口与判读范围

以下调研按 2026-12-05 官方文档与公开源码核对，沿用 Chapter05–08 的“实现对象 → 入口 → 验证问题”，不把不同机器上的公开数字排成速度榜。

| 框架与来源 | 性能工具怎样分层 | 复现实验至少补齐什么 |
| --- | --- | --- |
| [vLLM Benchmark Suites](https://docs.vllm.ai/en/latest/benchmarking/) | 分开测离线推理和在线服务，再结合执行剖析解释瓶颈 | 固定模型精度、输入/输出长度、到达率或并发、缓存冷热；区分 TTFT、ITL 与总吞吐 |
| [SGLang Benchmark and Profiling](https://docs.sglang.io/docs/developer_guide/benchmark_and_profiling) | 服务压测与模型/运行时剖析分别观察端到端和设备阶段 | 重复前缀比例、Radix 命中、分块与调度配置应随负载一起记录 |
| [TensorRT-LLM Benchmarking](https://nvidia.github.io/TensorRT-LLM/performance/perf-benchmarking.html) | Benchmark 连接模型/后端配置、数据集与吞吐延迟指标，设备时间线另用剖析工具观察 | 记录运行后端、构建或检查点身份、GPU/并行配置；计算核收益还要回到端到端负载验证 |
| [DeepInfer StatsLogger](https://github.com/deepseek-ai/DeepInfer/blob/main/deepinfer/engine/stats_logger.py)与 [ProfileManager](https://github.com/deepseek-ai/DeepInfer/blob/main/deepinfer/engine/profile_server.py) | 引擎记录模型步统计，可选剖析接口采集运行时轨迹；该接口当前只采驱动 Worker 所在卡 | 区分模型步、单卡轨迹和全实例结果；剖析控制 HTTP 接口不是完整在线生成服务基准 |

本教程的固定输入 A/B、原因指标、反向顺序配对和真实服务验收承担不同工作。借鉴外部工具时保留原始样本、计时起止点和版本，性能决策仍以相同负载下的本地结果为准。

## 教学实现与生产实现

| 教学实现先保证 | 生产工具通常还需要 |
| --- | --- |
| 单机、固定模型和少量负载 | 数据集采样、并发到达分布和长时间压测 |
| 基础延迟、吞吐和内存 | 百分位、SLO、功耗与多租户隔离 |
| CPU/CUDA 阶段归因 | 多进程、多 GPU、通信和跨节点时间线 |
| 单变量 A/B 与人工登记 | 自动基线选择、趋势存储和回归告警 |

## 继续阅读源码

阅读生产工具时先回答三个问题：负载在哪里固定，原始样本在聚合前保存在哪里，正确性检查与性能决策是否分开。

| 项目卡 | 本章使用它回答什么 |
| --- | --- |
| [llama.cpp](../../reference/ecosystem/local_and_delivery.md#llama-cpp) | 单机 CPU/GPU 如何固定模型、线程和量化条件 |
| [vLLM](../../reference/ecosystem/production_frameworks.md#vllm) | 离线吞吐与在线 TTFT/ITL 如何区分负载 |
| [SGLang](../../reference/ecosystem/production_frameworks.md#sglang) | 前缀缓存和调度变化如何进入服务 Benchmark |
| [TensorRT-LLM](../../reference/ecosystem/production_frameworks.md#tensorrt-llm) | GPU 构建身份、Nsight 证据与端到端结果如何分层 |
| [DeepInfer](../../reference/ecosystem/production_frameworks.md#deepinfer) | 模型阶段、异步调度和部署拓扑怎样进入同一证据链 |
