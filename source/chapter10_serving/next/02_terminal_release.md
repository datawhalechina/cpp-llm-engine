# 10.2 让所有终态走同一释放路径

请求可能正常完成，也可能在 waiting、Prefill、Decode 或写回阶段停止。每种终态最终都进入 <a href="https://github.com/datawhalechina/cpp-llm-engine/blob/main/code/chapter10_serving/src/service_core.cpp"><code>release_terminal()</code></a>。该函数只清理 `ServiceCore` 拥有的服务条目及其执行资源；`HttpAdapter` 的同步 Request 容器和 `AsyncServiceLoop` 的异步句柄由各自所有者随后清理。

## 终态来源

| 终态 | 触发来源 | 必须停止什么 |
| --- | --- | --- |
| Finished | 停止词元或长度上限 | 后续调度与词元写回 |
| Cancelled | 客户端断开或主动取消 | 后续模型执行 |
| TimedOut | Deadline 到期 | 排队或执行 |
| Failed | Executor、缓存事务或写回错误 | 当前事务和后续 step |

## 从事务结束到外层对象清理

调度步先在 Chapter08 完成当前缓存事务的提交或回滚，再把完成或失败写入 Request。取消与超时由服务入口直接写入 Request 终态。终态请求不会再次进入 `StepBatchPlan`，随后才由 `release_terminal()` 处理服务资源。

| 顺序 | 操作 | 验证事实 |
| --- | --- | --- |
| 1 | Chapter08 完成本步事务，Request 写入唯一终态 | 请求不再可调度 |
| 2 | `release_terminal()` 发布完整 K/V 块并释放请求数据面 | Radix 索引可继续持有共享块 |
| 3 | 清理词元历史、优先级记录和服务条目 | `inflight` 归零 |
| 4 | 记录终态与 released 指标 | 重复调用不重复计数 |
| 5 | Adapter 或异步循环清理外层 Request/Handle | 网络侧不再持有请求对象 |

Radix 索引拥有独立块引用，因此请求释放后仍可供后续请求命中。当前测试覆盖 waiting 取消、running 完成、显式超时、Executor 失败、重复释放，以及分页资源随请求终态归还。模型执行中的抢占式取消需要执行器提供中断点。

## 验证幂等释放

运行 `bash code/chapter10_serving/scripts/run.sh`。<a href="https://github.com/datawhalechina/cpp-llm-engine/blob/main/code/chapter10_serving/tests/terminal_release_test.cpp"><code>chapter10_terminal_release_test</code></a> 检查取消、超时、Executor 失败、重复释放和分页块归还，最终 `inflight` 与已占用块数都回到预期值。下一节把这些终态映射到 HTTP 请求和响应。
