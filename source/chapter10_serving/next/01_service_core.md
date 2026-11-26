# 10.1 用服务核心管理准入与等待队列

`ServiceCore` 接收请求、保存服务状态并调用 Chapter08 调度器。<a href="https://github.com/datawhalechina/cpp-llm-engine/blob/main/code/chapter10_serving/include/chapter10_serving/service_core.h"><code>service_core.h</code></a> 公开准入、单步执行、取消、超时和指标接口。logits 由执行器计算，K/V 物理布局由 Chapter07 管理，套接字字节由传输层解析。

## 调用链与所有权

| 对象 | 主要所有者 | ServiceCore 怎样使用 |
| --- | --- | --- |
| `Request`、`Runtime`、`Executor` | Chapter06 | 保存引用并推进生成 |
| `KvCacheTransaction`、K/V 载荷 | Chapter07 | 请求终态时触发释放 |
| `StepBatchPlan`、Scheduler | Chapter08 | 提交当前 running 集合和预算 |
| 性能证据 | Chapter09 | 输出固定负载所需指标 |
| HTTP 连接与 Writer | Chapter10 Transport | 接收事件，不进入模型对象 |

## 服务状态只保存一份

一个请求在 `ServiceCore` 中只有一个条目，依次处于等待、运行和终态。`Request` 内部保存生成阶段，调度器读取它但不复制；网络适配器通过请求 ID 观察结果，不维护第二套模型状态。

| 服务动作 | 更新的状态 | 交给其他层的工作 |
| --- | --- | --- |
| `admit` | 执行器绑定、缓存前缀估算、waiting 队列和准入指标 | 块引用、模型位置与 K/V 数值计算由缓存和执行器处理 |
| `dispatch_step` | 等待/运行集合、调度统计 | 候选选择规则由调度器处理 |
| `cancel/timeout` | Request 终态 | 已发送的 HTTP 响应头保持原状 |
| `release_terminal` | 服务条目和资源所有权 | 已记录的指标样本继续保留 |

当前依赖方向是 `Chapter10 ServiceCore → Chapter08 Scheduler → Chapter07 K/V / Chapter06 Runtime`：服务核心管理请求集合，调度器选择本步负载，缓存与生成运行时完成数据面工作。

准入先让 `ExecutorBatchRunner` 绑定请求级数据面，再估算可复用前缀。估算不修改 Radix 统计、块引用、Request 或模型 Context。请求获得空闲运行槽时，CPU/CUDA Factory 重新查询并采用仍然有效的前缀，同步共享块表、Request Prefill 游标和模型 Context；采用失败会进入失败终态并释放已绑定资源。

“绑定”是可选资源钩子。连续 K/V 或连续 MLA 上下文直接返回成功；工厂配置共享块池后，钩子建立请求 ID、页表和物理载荷之间的关系。

## 在执行前完成准入

准入回答“服务能否接管这个请求”。`ServiceCore::admit()` 先检查 request ID、请求状态和实例容量，再把请求加入 waiting 队列；模型是否在当前 step 执行由 Chapter08 决定。

| 结果 | 条件 | HTTP 常见映射 |
| --- | --- | --- |
| `Accepted` | 请求合法且容量足够 | 进入同步或流式处理 |
| `DuplicateId` | 活跃集合中已有同 ID | `409 Conflict` |
| `QueueFull` | waiting + running 达到上限 | `429 Too Many Requests` |
| `InvalidRequest` | 请求已终止或参数不合法 | `400 Bad Request` |

| 容量限制 | 保护的资源 | 生效位置 |
| --- | --- | --- |
| `max_inflight` | 服务持有的请求与上下文总量 | 准入阶段 |
| `max_running` | 同时进入调度候选的请求数 | waiting → running |
| token/block budget | 每步计算量和 K/V 容量 | Chapter08 Scheduler |

`ServiceCore` 持有一个跨模型步复用的 `PriorityAgingPolicy`。准入时记录基础优先级、估算前缀长度和入队序号。空闲运行槽先选高优先级请求；同级时选估算命中更长者，再用入队序号破平局。请求进入运行状态后，Chapter08 使用实际采用长度继续排序。配置批执行器时，同一步的解码候选通过一次模型批量调用推进。

## 验证生命周期与准入

运行 `bash code/chapter10_serving/scripts/run.sh`。`chapter10_service_core_test` 验证重复 ID、队列容量、运行槽位、前缀估算、等待/运行转换、Chapter08 调度、批量执行和指标更新；`chapter10_http_contract_test` 验证准入结果对应稳定的 HTTP 状态。有 TinyLlama 时，`real_tinyllama_serving_test` 进一步验证等待请求不预占缓存块、Radix 命中请求先执行，且终态只释放请求引用。
