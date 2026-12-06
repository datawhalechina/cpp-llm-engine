# 08.2 用单步计划组织连续批处理

连续批处理（Continuous Batching）不在请求开始时固定整批，而是在每个调度步重新读取运行集合。`StepBatchPlanner` 先生成只读计划，`ContinuousBatchScheduler` 再预留缓存、执行模型并提交结果。

词元预算、请求槽位和增量 K/V 块需求的统一计算见 [`F-SCHED-01`](../../reference/formulas.md#f-sched-01)。

## 计划同时表达候选和预算

Decode 每次消费一个词元。Prefill 默认消费剩余输入；Executor 支持分块时，Planner 才能按剩余预算截断。

| 计划信息 | 回答的问题 |
| --- | --- |
| `request_id`、`scheduled_index` | 候选属于哪个服务请求 |
| `prefill` | 本步执行 Prefill 还是 Decode |
| `token_count` | 本步为该请求处理多少输入词元 |
| `max_batch_tokens` | 本步最多处理多少词元 |
| `max_requests` | 本步最多接纳多少请求 |
| `max_prefill_chunk_tokens` | 单个 Prefill 片段的上限 |

## 一个调度步怎样执行

Planner 不预留 K/V，也不改变 Request。物理块是否足够由执行阶段询问 Chapter07；只有模型实际推进后才提交缓存计数。

```text
build read-only plan
  -> validate identities, phase and budgets
  -> reserve candidate K/V capacity
  -> run prefill chunk or decode token
  -> stage Request updates and sampling
  -> commit all K/V counts, then publish Requests
  -> emit token event
  -> 汇总本步统计
```

| 执行结果 | Request 变化 | 缓存动作 | 统计结果 |
| --- | --- | --- | --- |
| 成功推进 | 更新 Prefill 游标或生成词元 | 提交目标计数 | attempted、advanced 增加，生成时 generated 增加 |
| 容量不足 | 不调用模型 | 保持原计数 | deferred 增加 |
| 失败或无进展 | 失败或保持原状态 | 裁剪到执行前计数 | attempted 增加，advanced 保持不变 |
| 已处于终态 | 不进入计划 | 不变 | 不计入候选 |

代码中的 `scheduled_requests/scheduled_tokens` 统计实际发起的执行尝试，`advanced_requests/advanced_tokens` 统计真正推进的工作；两者之差用于定位模型失败或无进展。

同一运行集合中的请求 ID、Request 和底层 Executor 必须各自唯一。执行器先检查完整计划，包括索引、请求归属、阶段和预算，再修改缓存；这让完整 Prefill、Decode 批执行和逐请求回退使用相同的校验规则。

采样在 Request 副本上完成，页表全部提交成功后才发布请求结果。因此第二条请求采样或提交失败时，第一条也不会提前对外输出。本步模型 Context 若已经推进，则终止该分组并交给调用方释放；恢复外部页表计数不代表 Context 已恢复到可以重试的状态。独立分组之间分别提交，已完成分组保留结果。

下图把 Chapter06 的模型执行、Chapter07 的分页缓存与本章调度放进同一事务。终态后的资源释放由 Chapter10 ServiceCore 负责，不属于单步 Planner。

![一次调度步的资源事务](../../assets/diagrams/chapter08-step-transaction.svg)

## Prefill 和 Decode 怎样共享预算

Decode 默认先进入计划以保护逐词元延迟；检测到可分块 Prefill 时，Planner 为新请求保留最小词元和请求槽。假设预算为 4，A 需要 Decode 一个词元，B 有三个输入词元，计划可以同时容纳 `A:1 + B:3`。

当 `max_requests=1` 且存在可分块 Prefill 时，唯一槽位交给 Prefill，使新请求至少推进一个词元；这是当前明确的 TTFT 优先边界。持续有 Prefill 到达时，该规则可能增加 Decode 的词元间延迟，生产实现通常结合动态 chunk、Deadline 或独立 Prefill/Decode 配额处理。

| 固定请求批次 | 连续批处理 |
| --- | --- |
| 请求开始时组成一批 | 每个调度步重新选择 |
| 短请求等待长请求结束 | 终态请求下一步退出 |
| 新请求等待整批结束 | 新请求可参加下一步 |
| 主要限制请求数 | 同时限制请求数、词元数和 K/V 容量 |

可以用四个确定性请求验证这种差别：A 输入长度为 1、生成第 1 个词元就结束；B 输入长度为 7、生成第 5 个词元结束。让 A、B 同时进入运行集合，A 释放后立即补入较短的 C，并要求 C 在 B 仍运行时完成；随后再补入 D。这样能检查短请求释放后的槽位是否真正被利用，而不是等整批都结束后才串行启动下一组。

Engine 的 `embedding_request_service_test` 在同一服务中重复这个过程，逐步检查各请求的输出、Context 位置和析构。测试刻意使用单请求执行器，不注册 Tensor Batch Runner；运行集合的连续更替可以先在 CPU 上验证，多个请求真正共享算子计算则由下一步的张量组批验收。

## 验证计划与事务

```bash
cmake -S code/chapter08_scheduling -B /tmp/cpp-llm-chapter08-step \
  -DCMAKE_BUILD_TYPE=Release
cmake --build /tmp/cpp-llm-chapter08-step \
  --target chapter08_step_scheduler_test chapter08_cache_transaction_test -j2
ctest --test-dir /tmp/cpp-llm-chapter08-step \
  -R '^chapter08_(step_scheduler|cache_transaction)_test$' --output-on-failure
```

| 通过条件 | 对应规则 |
| --- | --- |
| `build()` 前后 Request 和 BlockTable 不变 | 计划阶段只读 |
| Prefill 与 Decode 可在同一步出现 | 混合负载进入同一预算 |
| 容量不足不调用 Executor | 资源检查先于模型执行 |
| 执行或采样异常后原请求未推进、无词元事件 | 暂存结果全部丢弃，请求转入失败终态 |
| 页表提交失败后撤销组内预留与已提交增量 | 外部缓存恢复；清理失败明确写入原因 |
| 回调抛异常前整个分组已提交 | 事件交付与执行事务分开处理 |
