# 10.4 处理 SSE、断连和写回背压

SSE 在 headers 发出后持续写入词元事件。<a href="https://github.com/datawhalechina/cpp-llm-engine/blob/main/code/chapter10_serving/include/chapter10_serving/response_writer.h"><code>ResponseWriter</code></a> 把正常写入、客户端断开和背压返回为显式结果。此时 HTTP 状态码已经确定，后续断连、超时或模型失败只能通过连接关闭、最终事件和服务指标表达。

## Writer 必须保证什么

| 方法或结果 | 含义 | ServiceCore 动作 |
| --- | --- | --- |
| `write_headers` | 建立流式响应 | 失败则取消请求 |
| `write_event` → Ok | 当前词元已交给 Transport | 继续执行 |
| `write_event` → ClientClosed | 客户端不再接收 | 标记 Cancelled |
| `write_event` → Backpressure | 暂时无法写出 | 当前取消请求并释放资源 |
| `finish` | Transport 结束响应 | 不重复释放模型资源 |

下图把模型词元提交和网络写回分成两个检查点。词元进入 Request 后才调用 Writer；如果连接在此时断开，服务停止后续生成并释放资源，但不会重发已经成功写出的事件。

![SSE 写回、断连与资源释放](../../assets/diagrams/chapter10-sse-disconnect.svg)

## 词元事件必须保持顺序

每个 event 携带 request ID 隐含的连接归属、token 和 step。后台事件循环交错推进多个请求，各网络线程等待自己的结果；同一请求的事件不能重排、重复或在终态后继续发送。

| 验证场景 | 通过条件 |
| --- | --- |
| 正常流 | token step 单调，最终 `stop` 只出现一次 |
| 首词元前断连 | 不写 token，服务资源释放 |
| 中途断连 | 已发 token 不重发，后续执行停止 |
| Deadline | 进入 TimedOut，不再 decode |
| 背压 | 当前停止生成、取消请求并释放，不静默丢 token |

## 同步与异步路径怎样结束

直接执行路径由 Adapter 写结束事件并调用 `writer.finish()`，再让 `ServiceCore` 释放终态请求并清理 Adapter 的 Request 容器。异步路径由后台事件循环先释放服务条目并完成 `AsyncRequestHandle`，网络线程读取结果后再写结束事件并调用 `writer.finish()`。两条路径共享终态语义，但网络对象与服务对象的清理顺序不同。

写回速度低于生成速度时，Writer 检测到背压后，当前实现取消请求并释放资源。异步句柄使用词元事件数组，单请求生成预算限制其最大积累量；需要暂停后恢复的生产实现应改用有界事件队列，并由传输层在连接重新可写时通知服务事件循环，同时保留 Request、Executor 和已提交 K/V。

## 验证事件顺序和断连

运行 `bash code/chapter10_serving/scripts/run.sh`。`chapter10_http_contract_test` 检查响应头、词元步数、终止事件以及 ClientClosed/Backpressure；`chapter10_async_service_test` 检查后台事件交付。暂停恢复仍需要独立的流量控制测试。下一节继续区分连接、请求和模型批次的并发。
