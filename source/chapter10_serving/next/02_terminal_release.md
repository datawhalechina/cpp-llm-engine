# 10.2 让所有终态走同一释放路径

请求可能正常完成，也可能在 waiting、Prefill、Decode 或写回阶段停止。每种终态最终都进入 <a href="https://github.com/datawhalechina/cpp-llm-engine/blob/main/code/chapter10_serving/src/service_core.cpp"><code>release_terminal()</code></a>。该函数只清理 `ServiceCore` 拥有的服务条目及其执行资源；`HttpAdapter` 的同步 Request 容器和 `AsyncServiceLoop` 的异步句柄由各自所有者随后清理。

## 终态来源

| 终态 | 触发来源 | 必须停止什么 |
| --- | --- | --- |
| Finished | 停止词元或长度上限 | 后续模型执行；已生成事件仍可交付 |
| Cancelled | 客户端断开或主动取消 | 后续模型执行 |
| TimedOut | 调用方投递显式超时通知 | 后续排队或模型执行 |
| Failed | Executor、缓存事务或写回错误 | 当前事务和后续 step |
| Rejected | 已准入请求被 Runtime 的上下文规则拒绝 | 模型执行，单独记录终态拒绝数 |

## 从事务结束到外层对象清理

调度步先在 Chapter08 完成当前缓存事务的提交或回滚，再把完成或失败写入 Request。取消与超时由服务入口直接写入 Request 终态。终态请求不会再次进入 `StepBatchPlan`，随后才由 `release_terminal()` 处理服务资源。

| 顺序 | 操作 | 验证事实 |
| --- | --- | --- |
| 1 | Chapter08 完成本步事务，Request 写入唯一终态 | 请求不再可调度 |
| 2 | `release_terminal()` 发布完整 K/V 块并释放请求数据面 | Radix 索引可继续持有共享块 |
| 3 | 清理词元历史、优先级记录和服务条目 | 该请求退出 `inflight` |
| 4 | 记录终态与 released 指标 | 重复调用不重复计数 |
| 5 | Adapter 或异步循环销毁 Request | 网络句柄只保留结果和待交付事件 |

全部请求退出后 `inflight` 才归零。请求释放只归还自身引用；Radix 索引可以继续持有共享块。自动检查墙钟截止时间需要额外的计时与通知机制，当前服务接受显式超时命令，测试也可按词元数触发该命令。

释放前先区分请求是否拥有缓存页表：waiting 请求可能在预留前就取消，此时只移除服务条目。已有页表的 `release()` 返回 `false`，或资源释放回调抛异常时，服务保留相关执行器、记录清理错误并拒绝新请求，交由应用重建实例。异步句柄收到释放失败，重复清理不会再次调用该请求的释放入口。此时服务条目移除不代表底层资源已经归还。正常释放验收应同时检查清理错误为零、请求引用已归还与服务条目数量。

Radix 索引拥有独立块引用，因此请求释放后仍可供后续请求命中。当前测试覆盖 waiting 取消、running 完成、显式超时、Executor 失败、重复释放，以及分页资源随请求终态归还。模型执行中的抢占式取消需要执行器提供中断点。

## 验证幂等释放

运行 `bash code/chapter10_serving/scripts/run.sh`。<a href="https://github.com/datawhalechina/cpp-llm-engine/blob/main/code/chapter10_serving/tests/terminal_release_test.cpp"><code>chapter10_terminal_release_test</code></a> 检查取消、超时、Executor 失败、重复释放和分页块归还，最终 `inflight` 与已占用块数都回到预期值。下一节把这些终态映射到 HTTP 请求和响应。
