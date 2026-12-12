# 08.6 对照成熟框架的调度重点

本教程把请求选择、K/V 资源和模型执行拆成独立对象，便于逐项验证。成熟框架更强调这些对象在设备容量、缓存命中和异步执行下如何协作。

## 对象映射

| 教学对象 | 成熟系统中的方向 | 生产系统继续处理什么 |
| --- | --- | --- |
| `StepBatchPlanner` | iteration/step scheduler | waiting/running 队列、优先级、抢占 |
| token/request budget | token、sequence、KV 容量预算 | 设备容量估计与动态负载 |
| Chunked Prefill | 长输入分段执行 | TTFT/ITL 权衡和动态 chunk |
| Chapter07 缓存接口 | cache manager | 前缀命中、共享、淘汰和分层缓存 |
| Executor batch | model runner input | Attention metadata、异步执行和多设备 |
| `OverlapScheduler` | async/overlap loop | 设备事件、占位输出和流水线状态 |

## 教学实现与生产实现

vLLM V1 使用统一的待计算词元差值覆盖 Prefill、Decode、前缀命中和推测解码；SGLang 把排序与 Radix Cache 命中结合；TensorRT-LLM 先做容量筛选，再组成 MicroBatch；llama.cpp 以 slot 和实用服务器参数组织连续批处理。

| 框架 | 怎样实现请求选择 | 本教程对应位置 |
| --- | --- | --- |
| [vLLM V1 Scheduler](https://github.com/vllm-project/vllm/blob/main/vllm/v1/core/sched/scheduler.py) | 用已计算与待计算词元差值组织本步工作，并联合词元预算、K/V 分配与抢占 | 08.2、08.3、08.5 |
| nano-vLLM | 最小 Python Scheduler 与 Paged KV 骨架 | 08.2、08.4 |
| Mini-SGLang | Prefill/Decode 队列和 normal/overlap loop | 08.3、08.5 |
| [SGLang Scheduler](https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/managers/scheduler.py) | 结合前缀命中组织 Prefill 候选，维护运行批次；普通循环与重叠循环分别组织主机和设备工作 | Chapter07、08.3、08.5 |
| [TensorRT-LLM PyTorch Scheduler](https://github.com/NVIDIA/TensorRT-LLM/blob/main/docs/source/torch/scheduler.md) | CapacityScheduler 先筛出资源能容纳的请求，MicroBatchScheduler 再选择实际微批次 | 08.2、08.4 |
| [DeepInfer Scheduler](https://github.com/deepseek-ai/DeepInfer/blob/main/csrc/engine/scheduler.hpp) | 结合等待/运行序列、块资源和 Prefill/Completion 实例角色生成调度结果，再交给 Worker | 08.2、08.5；实例角色留作分布式扩展 |
| llama.cpp | slot、连续批处理和共享上下文容量 | 08.1、08.2 |

核验日期为 2026-12-05。比较时先固定“本步预算、缓存是否可用、未完成工作是否可再次提交”这三个问题，再看各框架策略。重叠调度需要跟踪尚未完成的设备工作，不能只把同步循环放进后台线程。DeepInfer 的公开离线引擎可用于调度对照，其实例角色与接口也不等于已经提供完整的跨机路由和 K/V 传输系统。

## 继续阅读源码

| 项目卡 | 追踪问题 |
| --- | --- |
| [vLLM](/reference/ecosystem/production_frameworks#vllm) | Scheduler 输出怎样连接 KV manager 和 model runner |
| [nano-vLLM](/reference/ecosystem/teaching_projects#nano-vllm) | 最小代码怎样表达 token budget 和分页位置 |
| [Mini-SGLang](/reference/ecosystem/teaching_projects#mini-sglang) | normal loop 与 overlap loop 的事件顺序 |
| [SGLang](/reference/ecosystem/production_frameworks#sglang) | LPM 怎样利用前缀命中并受缓存预算约束 |
