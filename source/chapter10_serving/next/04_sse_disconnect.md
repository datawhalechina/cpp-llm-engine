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

下图把模型生成和网络消费分成两条时间线。异步循环将词元写入句柄，网络线程随后读取并交付；生成不等待每次网络写出。连接写失败后，网络线程投递取消命令，服务在下一控制点处理，已完成的模型步保持原样。

![SSE 写回、断连与资源释放](../../assets/diagrams/chapter10-sse-disconnect.svg)

## 词元事件必须保持顺序

每个 event 携带连接所属请求的 token 和 step。同一请求的事件保持顺序、只发送一次。模型终态后不再产生新词元，但网络线程仍可排空已缓存事件；网络结束事件写出后才停止发送。

| 验证场景 | 通过条件 |
| --- | --- |
| 正常流 | token step 单调，最终 `stop` 只出现一次 |
| 首词元前断连 | 不写 token，服务资源释放 |
| 中途断连 | 已发 token 不重发，后续执行停止 |
| 显式超时通知 | 下一控制点进入 TimedOut，不再开始新的 decode |
| 模拟 Writer 返回背压 | 投递取消并释放请求，停止后续模型步 |

## 同步与异步路径怎样结束

直接执行路径由 Adapter 写结束事件并调用 `writer.finish()`，再让 `ServiceCore` 释放终态请求并清理 Adapter 的 Request 容器。异步路径由后台事件循环先释放服务条目并完成 `AsyncRequestHandle`，网络线程读取结果后再写结束事件并调用 `writer.finish()`。两条路径共享终态语义，但网络对象与服务对象的清理顺序不同。

接口中的 `Backpressure` 表示暂时无法写出，模拟 Writer 测试验证收到该结果后取消请求。真实 cpp-httplib 传输通过 16 个事件的有界队列连接生产者与套接字；队列满时写入方等待，网络写失败映射为断连。异步句柄本身仍保存至多生成预算数量的事件，有界网络队列不会自动暂停模型计算。

准备或准入失败发生在响应头提交前，返回 JSON 错误和对应的 400、409、429 或 503；SSE 响应头提交后的模型错误改用结束事件。真实传输先等待 Adapter 的响应头握手，再建立分块响应，避免把错误响应变成 200 空流。

## 验证事件顺序和断连

运行 `bash code/chapter10_serving/scripts/run.sh`。`chapter10_http_contract_test` 检查响应头、词元步数、终止事件以及 ClientClosed/Backpressure；`chapter10_async_service_test` 检查后台事件交付。暂停恢复仍需要独立的流量控制测试。下一节继续区分连接、请求和模型批次的并发。
