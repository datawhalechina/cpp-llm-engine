# 10.5 区分连接并发、请求并发和张量组批

“同时处理多个请求”可能发生在不同层。连接线程并发表示网络层可同时接入；<a href="https://github.com/datawhalechina/cpp-llm-engine/blob/main/code/chapter10_serving/src/request_worker.cpp"><code>RequestWorkerPool</code></a> 表示多个独立上下文在线程中重叠；张量组批则表示多个请求进入同一次模型调用。

| 并发层级 | 实际发生什么 | 当前证据 |
| --- | --- | --- |
| 传输层接入 | 网络库接收多个连接并投递类型化请求 | cpp-httplib 回环 |
| 异步服务循环 | 网络线程等待各自结果；后台单线程修改服务状态 | `chapter10_async_service_test` |
| `ServiceCore` 多请求状态 | 等待/运行集合保存多个请求，API 由事件循环单线程调用 | 准入与状态测试 |
| 模型步组批 | 一个调度步选择多个请求 | Chapter08 `StepBatchPlan` |
| 张量组批 | 多行激活进入一次模型或算子调用 | Chapter08 批量执行证据 |

下图从连接入口一直追踪到模型调用。多个连接可以并发调用异步 Adapter，但只有后台事件循环调用 `ServiceCore`。`ServiceCore` 保存多个请求不等于张量组批；多个请求的激活进入同一次模型调用时，才属于张量组批。

## 三种收集或组批发生在不同阶段

| 机制 | 所在阶段 | 合并的工作 | 是否合并模型计算 |
| --- | --- | --- | --- |
| 请求准备组批 | HTTP 解析后、准入前 | 图片处理、视觉编码、嵌入和 Executor 构造 | 可合并视觉编码，语言生成尚未执行 |
| 提交收集窗口 | 异步事件循环接收请求时 | 让一组请求接近同时进入 `ServiceCore` | 否，只增加形成后续批次的机会 |
| 模型张量组批 | Chapter08 选择执行负载后 | 多行激活进入同一次 Linear/Decoder 调用 | 是 |

请求准备收集器设置单批请求数与等待窗口；异步服务循环只在空闲时使用提交收集窗口。窗口越长，形成批次的机会越多，首个请求增加的等待也越长。准备阶段另设在途请求数与原始请求体字节额度，提交阶段另设积压请求数与提示词词元额度，均在超限时拒绝新工作。SmolVLM 验收使用准备组批和 10 ms 提交窗口；通用文本服务的提交窗口默认是 0 ms。

![连接并发、请求并发与张量组批](../../assets/diagrams/chapter10-concurrency-layers.svg)

## 默认服务路径

准备完成的请求先写入提交缓冲，再由服务线程办理准入，进入 ServiceCore 的等待集合，获得运行槽后才执行模型。`snapshot().queued_submissions` 表示仍在共享提交缓冲中的数量，`waiting` 表示已经准入但仍等待运行的请求数。服务线程取出的交接批次也占用提交额度，直到逐个办理准入；因此容量账本可能短暂大于快照中的共享队列长度。

默认图文路径是 `网络线程 → 请求准备收集器 → AsyncServiceLoop → ServiceCore → StepBatchPlan → batch runner`。纯文本请求可以跳过批量准备器。网络连接并发提交，后台事件循环串行修改服务状态；调度器选择多个请求后，batch runner 才可能把它们组成一次模型调用。

## 并发对象必须隔离

共享 Model 权重可以只读复用，每个请求的 token history、位置、Sampler 状态、Context 和 K/V 所有权必须独立。ServiceCore 只把可运行集合提交给 Scheduler，不在 Worker 内复制全局队列。

| 可以共享 | 必须请求私有 |
| --- | --- |
| Model 权重、只读配置、Kernel 实现 | Request、Executor/Context、K/V 页表 |
| 模型权重、只读调度配置 | 显式超时通知、流式 Writer、错误状态 |
| 统计定义 | 单请求时间戳和词元顺序 |

网络线程用 `AsyncRequestHandle` 投递取消或超时，使控制消息绑定到具体的一次请求。数字 ID 可复用，但旧请求的控制消息不会作用于新请求。

## CPU 请求线程实验

`RequestWorkerPool` 是独立的 CPU 请求级重叠实验。它让多个私有 Context 在线程中并行执行，但绕过 `StepBatchPlan`，且使用 `BlockPool` 时会拒绝运行。Chapter08 张量组批则把多行激活交给同一次模型调用。前者验证线程隔离，后者验证共享模型的批执行，两组结果回答不同问题。

## 验证并发隔离

运行 `bash code/chapter10_serving/scripts/run.sh`。`chapter10_async_service_test` 检查并发 HTTP 调用、事件隔离、准入结果和资源释放；<a href="https://github.com/datawhalechina/cpp-llm-engine/blob/main/code/chapter10_serving/tests/request_worker_test.cpp"><code>chapter10_request_worker_test</code></a> 检查独立 CPU Context 的线程重叠。下一节从请求状态时间点产生可观测证据。
