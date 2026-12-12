# 08.0 在每个执行步选择请求并组织批次

本章把多个单请求生成循环放进同一个调度步：读取请求状态与词元预算，选择本步执行的请求，预留缓存，再组织批次并提交结果。

![从请求选择、缓存预留到批执行与提交](../assets/diagrams/chapter08-scheduling.svg)

先用固定轮转建立基线，再引入连续批处理、优先级老化和分块预填充。组批计划决定谁一起执行，模型与计算后端决定哪些计算真正合并。

## 正文目录

| 页面 | 核心问题 |
| --- | --- |
| [08.1 调度规则与基线](./01_scheduler_baseline.md) | 服务、调度、缓存与设备执行怎样分工 |
| [08.2 单步计划与连续批处理](./02_step_batching.md) | 预算与请求状态怎样形成可执行计划 |
| [08.3 长输入、优先级与公平性](./03_chunked_priority.md) | 怎样分块处理长输入，并照顾等待请求 |
| [08.4 真实批量执行](./04_tensor_batch.md) | 计划怎样进入批量线性层或专家分组计算 |
| [08.5 重叠计划校验](./05_overlap_scheduling.md) | 提前准备的计划怎样在状态变化后失效 |
| [08.6 框架对照](./06_framework_comparison.md) | 成熟框架怎样组织预算、资源与批次 |

代码结构、源码索引与运行入口见[本章代码说明](https://github.com/datawhalechina/cpp-llm-engine/blob/main/code/chapter08_scheduling/README.md)。
