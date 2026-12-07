# Chapter 08 代码：调度与批处理

本章在 Chapter06 Runtime 和 Chapter07 分页 KV Cache 之上选择下一轮要执行的请求。调度器处理的是请求、词元和缓存容量预算，不负责网络接入，也不实现模型算子。先阅读 [`Chapter08 导读`](../../source/chapter08_scheduling/next/intro.md)，再运行：

```bash
bash code/chapter08_scheduling/scripts/run.sh
```

## 代码架构

调用方拥有 `Request`、`Sampler` 和请求专属 Executor；Chapter08 只保存策略状态或本步临时计划。同步执行按以下顺序连接 Chapter06 与 Chapter07：

```text
ScheduledRequest[]
       │
       ▼
StepBatchPlanner ── PriorityAgingPolicy
       │           └── cached_prefix_tokens
       │ StepBatchPlan（只读候选）
       ▼
ContinuousBatchScheduler
       ├── KvCacheTransaction：reserve / commit / trim
       ├── ExecutorBatchInput：token / position / request ID / K/V slot
       ├── ExecutorBatchRunner：Prefill / Decode 分组执行
       ├── Runtime：在 Request 副本上采样和更新进度
       └── StepTransaction：提交全部页表，再发布请求结果
```

Planner 不修改请求和缓存；同优先级、同等待时间的 Prefill 请求优先选择 `cached_prefix_tokens` 更长者。waiting 阶段的数值是 CPU/CUDA Factory 给出的无副作用估算，只决定哪个请求先获得运行槽；ServiceCore 提升请求时重新查询并采用真实前缀，再把实际长度交给 Planner。

执行前统一检查请求 ID、Request/Executor 别名、候选索引、阶段和词元预算。Runner 支持完整初始 Prefill 时先收集预填充分组，再收集可批执行的 Decode；其余候选逐请求执行。每个分组有独立事务，已提交分组不受后续分组失败影响。

`StepTransaction` 保存 Request 副本和原缓存计数，先预留，再执行模型并在副本上采样。全部页表提交成功后，以不抛异常的交换发布整个分组的 Request，最后逐条发送事件。模型、采样或提交失败时，丢弃副本、裁剪外部缓存并将组内请求置为失败；裁剪失败写入失败原因。Runner 的正常失败返回仍须恢复自身 Context，但模型已成功推进后的采样/提交异常采用终止处理：调用方释放这些 Context，不能重试为原状态。随机采样器的内部状态也不参与回滚。

共享前缀下的事务失败也遵循同样顺序：裁剪本步私有预留，保留调用前的共享块引用；请求终态释放后只剩前缀索引持有的引用。组合测试让第二个页表提交失败，检查两个 Request 均未发布新词元、共享引用不变，最后逐个释放并恢复块池容量。

回调发生在提交之后；回调异常只终止对应的非终态请求，其他行继续通知，已提交词元保留。`OverlapScheduler` 保存计划和快照，并用共享引用保持 Executor 身份；Request、Sampler、策略和缓存对象由调用方保持存活。它不拥有物理块，也不执行设备事件重叠。

调度链分为五层：Chapter10 管理 admission 与 waiting/running，Chapter08 负责单步选择和事务编排，Chapter07 管理 K/V 资源，模型 Executor 组织真实批次，CPU/CUDA Backend 执行算子。Chapter08 不承担网络接入和设备 Kernel 调度。

`ExecutorBatchRunner` 固定批次提交规则，不要求所有模型使用同一种 K/V 数据面。当前四条真实路径如下：

| 模型路径 | 请求历史 | 跨请求合并的计算 | Chapter07 分页事务 |
| --- | --- | --- | --- |
| TinyLlama CPU/CUDA | 每请求标准 GQA K/V | 批量 Linear、LM Head，CUDA 还复用批量工作区 | 已接入 BlockTable、分页 payload 与 Radix 前缀 |
| Qwen1.5-MoE CPU | 每请求分层标准 K/V | 同层权重加载与专家分组 | 当前由模型 Context 持有，尚未绑定分页数据面 |
| DeepSeek-V2-Lite CPU | 每请求低秩 MLA K/V 与位置 Key | 同层权重加载与 MoE 专家分组 | Chapter07 已固定 CPU 分页载荷；真实 CPU Factory 仍使用连续 Context |
| DeepSeek-V2-Lite CUDA | 每请求低秩 MLA K/V 与位置 Key | 按专家打包请求行，批量执行 Gate/Up/Down；共享专家处理完整批次 | Factory 已绑定分页 MLA 数据面，真实双请求提交与终态释放已验证 |

## 阅读顺序与资产

| 模块 | 学习内容 | 验证 |
| --- | --- | --- |
| `RoundRobinScheduler`、`TensorBatchScheduler` | 从逐请求轮转过渡到教学批执行 | `chapter08_scheduler_test` |
| `StepBatchPlanner`、`ContinuousBatchScheduler` | 在请求数和词元预算内混合 Prefill 与 Decode | `chapter08_step_scheduler_test` |
| `PriorityAgingPolicy`、`cached_prefix_tokens` | 优先级、等待老化、缓存命中和平局顺序 | `chapter08_priority_aging_test`、`chapter08_step_scheduler_test` |
| `OverlapScheduler` | 预计算下一批，并在请求状态变化后拒绝旧计划 | `chapter08_overlap_scheduler_test` |
| 缓存事务与批输入 | 预留 KV 槽位、执行、提交或回滚 | `chapter08_cache_transaction_test` |
| Ragged Tensor Batch | Chapter06 教学 Transformer 的批量 Prefill 前置能力 | `chapter08_tensor_batch_test`（integration） |
| `ExecutorBatchInput`、`ExecutorBatchRunner` | 把 Decode 候选交给真实模型批量执行 | `chapter08_cache_transaction_test`、真实模型测试 |

`StepBatchStats::scheduled_*` 表示已经发起的执行尝试，`advanced_*` 表示实际推进的请求和模型词元，`generated_tokens` 只统计新生成词元。失败或无进展会留下 attempted 与 advanced 的差值。

1. 从 `scheduler.cpp` 对比 Round-robin 和 Tensor Batch，理解“选择请求”与“合并执行”的区别。
2. 阅读 `StepBatchPlanner::build()`，观察请求数预算、词元预算、缓存命中和 Chunked Prefill 如何共同决定批次。
3. 阅读 `ExecutorBatchInput` 和 `ContinuousBatchScheduler::run_step()`，跟踪缓存预留、批输入、模型执行、请求推进和缓存提交。
4. 阅读 `PriorityAgingPolicy`，确认高优先级与长时间等待如何平衡。
5. 最后阅读 `OverlapScheduler`，理解预计算计划为什么必须绑定请求、模型和页表快照。

一次调度步遵循“计划、校验、预留、执行、暂存采样、提交页表、发布请求、发送事件”顺序。容量不足时请求留到下一轮；异常时由事务清理预留。暂存 Request 会复制词元历史，这是本章用来说明提交顺序的实现；扩展到长历史时可改为暂存增量，并保持同样的发布规则。

## 运行与验证

默认脚本运行本章六组测试：

```bash
bash code/chapter08_scheduling/scripts/run.sh
```

`chapter08_cache_transaction_test` 覆盖确定性故障点、执行器/Runner/采样器异常、页表部分提交、清理失败和提交后的回调异常，同时检查输出事件、Request 原进度、终态与空闲块。`chapter08_overlap_scheduler_test` 还检查对象替换、同长度输入替换、页表释放重绑和跨调度器计划拒绝。修改事务或失败恢复后运行包含严格警告与 Sanitizer 的专项门禁：

```bash
npm run test:fault-injection
```

有 TinyLlama GGUF 和已构建的 llama.cpp 时，再验证真实 Decode batch：

```bash
bash code/chapter08_scheduling/scripts/run_real_batch.sh
```

本地已有 Qwen1.5-MoE Q3_K_M 时，可以验证两个请求从 Prefill 进入同一次 MoE Decode batch：

```bash
bash code/chapter08_scheduling/scripts/run_qwen15_moe_batch.sh
```

本地已有 DeepSeek-V2-Lite Q2_K 时，可以验证两个独立 MLA Context 进入同一次按层 Decode batch：

```bash
bash code/chapter08_scheduling/scripts/run_deepseek_v2_lite_batch.sh
```

有 CUDA 12.8 和可用 NVIDIA GPU 时，可以验证相同的请求隔离规则如何进入设备端专家批执行：

```bash
CUDA_HOME=/usr/local/cuda-12.8 \
bash code/engine/scripts/run_deepseek_v2_lite_cuda_batch.sh
```

需要复核多个连续调度步的性能与输出时，运行 Chapter09 固定四请求队列实验：

```bash
bash code/chapter09_performance/scripts/run_qwen15_moe_scheduling_ab.sh
```

## 扩展入口

| 已接入路径 | 批量执行边界 |
| --- | --- |
| TinyLlama CPU/CUDA | 多行 Linear、分页 K/V 和真实解码批次 |
| Qwen1.5-MoE CPU | 请求 Context 隔离，同层输入按专家分组 |
| DeepSeek-V2-Lite CPU/CUDA | 独立 MLA 历史，FFN 输入按专家分组；CUDA 使用分页 MLA 事务 |
| SmolVLM CUDA | 等长图文请求可进入 Packed Prefill，语言解码进入 `CudaEmbeddingBatchRunner`；两者都保持请求 Context 隔离 |

后续扩展包括变长多请求 Prefill Tensor batch、DeepSeek CPU Factory 分页绑定、设备端融合路由与拆回、Deadline、协作式抢占、设备事件重叠和开放环到达率。每项扩展保持分组发布规则，并分别定义可恢复失败和必须销毁 Context 的失败。
