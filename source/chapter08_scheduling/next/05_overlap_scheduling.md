# 08.5 为重叠调度固定状态版本

同步调度器按“计划、执行、提交”串行推进。重叠调度希望在设备执行批次 N 时提前准备 N+1。本节先实现其中的计划校验部分：`OverlapScheduler::prepare()` 保存计划和状态快照，`dispatch()` 核对后同步执行；状态已变化就返回 `Stale`，由调用方重新 `prepare()`。设备事件、并行线程和自动重建属于后续扩展。

## 预计算计划为什么需要重新校验

```text
同步：plan N -> execute N -> commit N -> plan N+1

重叠：plan N -> execute N ----------------> commit N
                 plan N+1 (speculative) ----> validate / dispatch
```

上图是重叠执行的目标时序。若计划 N+1 读取 N 尚未提交时的状态，N 完成后词元位置、终态、K/V 提交数或优先级版本都可能变化，因此旧计划必须重新检查。

| 快照 | 检查内容 |
| --- | --- |
| 批次来源与 ID | 同一调度器产生，单调消费；拒绝重放、倒序和其他实例的计划 |
| Request / Sampler | 对象身份、阶段、输入与词元历史、Prefill 进度、生成长度、终态 |
| Executor | 对象身份、模型位置、K/V 层数和存储能力 |
| 缓存与 BlockTable | 缓存对象身份、控制面修订号、物理块映射和已提交词元数 |
| 优先级策略 | 对象身份与等待老化版本 |

页表释放后可能重新分配到原来的物理块，这时只比较词元数和块编号会漏检。`KvCacheTransaction::revision()` 在控制面修改时递增，能识别这种“值相同、期间已释放重绑”的情况。当前使用整个缓存的修订号，因此其他请求修改缓存也会保守地使计划失效。

快照检查采用单线程调用约定：调用方在准备与分发期间保持 Request、Sampler、策略和缓存存活；分发中的校验与执行之间不插入并发修改。扩展到多线程时需要锁或串行执行队列保护这段过程。

## 预计算计划会得到哪些结果

| 条件 | 分发结果 | 是否调用生成运行时 |
| --- | --- | --- |
| 所有快照一致且计划非空 | `Executed` | 是 |
| 计划没有候选 | `Empty` | 否 |
| 请求、模型、页表或策略已变化 | `Stale` | 否 |
| 关闭重叠计划 | `SynchronousFallback` | 按当前状态重新构建同步计划 |

## 验证计划失效

```bash
cmake -S code/chapter08_scheduling -B /tmp/cpp-llm-chapter08-overlap \
  -DCMAKE_BUILD_TYPE=Release
cmake --build /tmp/cpp-llm-chapter08-overlap \
  --target chapter08_overlap_scheduler_test -j2
ctest --test-dir /tmp/cpp-llm-chapter08-overlap \
  -R '^chapter08_overlap_scheduler_test$' --output-on-failure
```

| 已验证 | 不应误读为 |
| --- | --- |
| 同步与预计算路径结果一致 | CPU 调度已经与 GPU Kernel 并行 |
| 取消、前序推进和策略变化使计划失效 | 已有设备完成事件 |
| 关闭后安全回退 | 已有双缓冲模型输出 |
| 修改后续调度元数据不改变已准备候选 | 可以跳过执行前状态校验 |

下图将“提前准备”的目标时序和“可以执行”的校验规则分开。执行状态或受检对象变化会使预计算计划失效；单独修改下一轮的排队优先级元数据不会改写已准备候选。当前分发使用逐请求执行路径，真实模型 Runner 的组批由 08.4 的同步调度器负责。

![重叠调度的快照与失效](../../assets/diagrams/chapter08-overlap-timeline.svg)
