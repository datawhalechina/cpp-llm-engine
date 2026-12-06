# 10.6 从请求时间线产生指标

指标来自明确的状态转换。<a href="https://github.com/datawhalechina/cpp-llm-engine/blob/main/code/chapter10_serving/src/service_core.cpp"><code>ServiceCore</code></a> 使用单调时钟记录准入、进入运行状态、首词元和终态；`HttpAdapter` 把这些事实序列化为 Prometheus 文本。

接受、终态、在途和释放计数的守恒关系见 [`F-SERVE-01`](../../reference/formulas.md#f-serve-01)。

## 核心计数与延迟

| 指标 | 更新位置 | 回答的问题 |
| --- | --- | --- |
| `accepted/queue_full/duplicate` | 准入 | 请求是否进入服务 |
| `waiting/running/peak_inflight` | 准入、提升与释放 | 实例压力有多大 |
| `generated_tokens` | 调度器返回的模型步统计 | 服务完成多少生成工作 |
| cancelled/timed_out/failed | 统一释放时按 Request 终态计数 | 请求为何停止 |
| released / cleanup_errors | 服务条目移除 / 清理回调异常 | 条目是否退出，资源归还是否出现错误 |
| rejected | 已准入请求被 Runtime 拒绝 | 生成预算是否符合上下文限制 |
| 排队时间 | 准入 → 运行 | 容量或调度等待多久 |
| TTFT | 准入 → 模型首词元回调 | 服务核心多久生成首词元 |
| 完成时间 | 准入 → 终态 | 请求多久结束 |

## 当前端点输出什么

当前 `/metrics` 输出无标签的计数器、状态值和延迟 `_sum/_count`。它可以核对请求守恒、当前压力、累计词元和平均延迟；P50/P99 需要 Chapter09 原始样本或后续直方图。

这里的首词元计时不包含准入前分词、图片准备、提交缓冲等待和网络交付。客户端端到端首词元延迟从发起请求计到收到第一个事件，需在客户端测量；完整响应客户端要等全部生成结束后才收到结果。`serving_queued_submissions` 和 `serving_submission_rejections_total` 补充提交阶段观测，准备器的在途字节与拒绝计数通过 `stats()` 获取。

## 怎样查看一次执行失败

当 HTTP 返回通用运行错误时，先按请求 ID 找服务内部原因。异步循环在回收失败请求前，将请求 ID 与 `failure_reason()` 保存到 `snapshot().last_failure`；它只保留最近收集的一条失败诊断，后续成功请求不会清除该记录。SmolVLM 检查入口据此将底层错误写入 stderr。

客户端仍得到通用 HTTP/SSE 错误，指标端点也只输出计数与延迟。诊断记录属于服务内部观测，完整历史需要接入结构化日志。用预填充失败、解码失败和执行异常验证这条链时，同时检查资源释放，以及失败后下一个请求能否正常完成。

## 生产观测还需要什么

| 证据 | 适合回答 | 最小关联键 |
| --- | --- | --- |
| 带标签指标与直方图 | 分模型总量、速率和延迟分布 | service/model/负载标签 |
| 结构化日志 | 单次错误和状态转换 | request ID |
| 链路追踪（Trace） | 跨传输层、调度器和执行器的耗时 | trace/span ID |

这些对象是从当前指标端点继续扩展的方向，不属于现有 `/metrics` 输出。标签需要控制基数，request ID 只进入日志或 Trace，不作为 Prometheus 标签。

## 验证指标口径

运行 `bash code/chapter10_serving/scripts/run.sh`。`chapter10_service_core_test` 应核对 accepted、running、generated_tokens、terminal 和 released 计数；`chapter10_http_contract_test` 应确认 metrics 端点只序列化这些事实。需要中位数或尾延迟时，将原始样本交给 Chapter09，不在服务端从总和反推。下一节使用真实模型核对整条时间线。
