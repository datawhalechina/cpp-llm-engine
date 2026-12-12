# 09.0 用证据判断性能变化

本章先确认输出正确、固定模型与输入条件，再测量延迟、吞吐和内存。性能剖析解释时间花在哪里，基线与候选实现的 A/B 对照用于判断优化是否值得保留。

![从正确性检查、测量与性能剖析到优化决策](../assets/diagrams/chapter09-performance.svg)

CPU、CUDA、MoE 和图文请求使用相同的比较方法，分别记录运行条件、原始样本与结论。

## 正文目录

| 页面 | 核心问题 |
| --- | --- |
| [09.1 正确性与负载](./01_correctness_workload.md) | 哪些结果与输入条件需要先确认 |
| [09.2 实验入口](./02_benchmark_setup.md) | 怎样预热、重复测量并保存样本 |
| [09.3 指标与统计](./03_metrics.md) | 延迟、吞吐与内存指标怎样计算和比较 |
| [09.4 性能剖析工具](./04_profiling_tools.md) | 怎样使用主机工具、Nsight Systems 与 Nsight Compute |
| [09.5 热点归因](./05_hotspot_attribution.md) | 怎样从阶段耗时找到主要成本 |
| [09.6 流水线优化](./06_pipeline_optimization.md) | 怎样减少阶段间的等待、搬运与重复工作 |
| [09.7 A/B 与决策](./07_ab_decision.md) | 怎样判断保留、回退、补测或不可比 |
| [09.8 框架对照](./08_framework_comparison.md) | 成熟框架怎样测量和解释推理性能 |

代码结构、实验入口与结果目录见[本章代码说明](https://github.com/datawhalechina/cpp-llm-engine/blob/main/code/chapter09_performance/README.md)。
