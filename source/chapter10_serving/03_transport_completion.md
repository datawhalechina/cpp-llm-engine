# 10.3 用传输层接入完整响应 Completion

传输层（Transport）负责监听、HTTP 解析、响应写出和连接事件；<a href="https://github.com/datawhalechina/cpp-llm-engine/blob/main/code/chapter10_serving/include/chapter10_serving/http_adapter.h"><code>HttpAdapter</code></a> 负责路由与参数语义；`ServiceCore` 负责请求生命周期。更换网络库时，后两层接口约定保持不变。

## 从网络字节到服务请求

| 层 | 输入与输出 | 交给下一层的内容 |
| --- | --- | --- |
| 传输层 | 套接字、HTTP 方法/路径/请求体、分块数据 | 解析后的请求和连接事件 |
| `HttpAdapter` | Completion 参数、状态码、SSE 事件 | 类型化请求和写回结果 |
| `ServiceCore` | 准入、执行、取消、指标 | 调度步和模型执行 |

`ResponseWriter` 是传输层与适配器之间的窄接口，只暴露响应头、事件、结束和连接状态。网络库对象停留在该接口之外，`ServiceCore` 只接收与请求生命周期有关的结果。

服务进程的模型路径、监听地址、端口、后端和实现策略由命令行或部署环境提供。传输层在启动时完成解析，再把类型化配置交给执行器工厂和 `ServiceCore`。请求自身的生成参数由 `HttpAdapter` 校验，与进程级后端配置分开。

cpp-httplib 可以并发接收连接，`ServiceCore` 仍按单线程状态机运行。真实服务入口通过 `AsyncServiceLoop` 连接两者：网络线程提交类型化请求并等待自己的词元事件，后台线程是 `ServiceCore` 的唯一调用者。多个连接可以进入等待队列，再共同参与 `StepBatchPlan`。

## 跟踪一次完整响应 Completion

完整响应 Completion 会在生成结束后一次返回结果。它描述客户端看到的响应方式，不限定服务内部怎样执行：兼容路径由当前网络线程直接推进 `ServiceCore`，真实并发入口则把请求提交给 `AsyncServiceLoop`，由后台线程推进同一生命周期。

| 阶段 | 主要动作 | 失败映射 |
| --- | --- | --- |
| 解析 | method、path、request ID、prompt tokens | `400` 或 `404` |
| 准备 | 分词、图片、Executor/Context；检查准备额度与结果有效性 | `400`、`429` 或 `500` |
| 准入 | 重复 ID、提交与服务容量、执行器绑定 | `409`、`429` 或 `503` |
| 执行 | 调度 step 直到终态 | `408`、`499` 或 `500` |
| 响应 | token IDs、数量、finish reason | `200` |
| 释放 | K/V、Context 和服务条目 | 检查清理错误；资源释放失败时停止准入并返回服务不可用 |

## 准入前准备模型输入

真实文本服务在应用组合层持有分词器（Tokenizer），并把文本到词元序列的回调注入 `HttpAdapter`。教学测试直接传入 `prompt_tokens`，固定输入并避免依赖模型文件；真实模型入口传入文本 `prompt`，使用对应模型的分词器。

图文请求还需要图片解析、视觉编码、嵌入拼接和请求执行器构造。`CompletionRequestPreparer` 负责准备一个请求；`CompletionRequestCollector` 在有界等待窗口内收集多个 HTTP 请求，再调用模型专属的批量准备函数。准备成功后得到词元位置与请求执行器，随后才进入 `ServiceCore::admit()`；准备失败直接映射为请求错误，不占用服务运行槽。

单请求准备与批量准备共用结果检查：提示词位置不能为空，专用准备器必须提供执行器，展开后的输入与生成预算应满足上下文限制。准备器抛异常返回通用模型错误，入口容量不足返回 429。真实传输另外限制单个请求体为 16 MiB，超限由网络库返回 413，避免大载荷先进入模型准备。

请求准备属于输入处理层，准备组批也不等于语言模型张量组批。前者复用图片或视觉编码工作，后者由 Chapter08 在模型执行阶段形成。

## 验证协议适配

运行 `bash code/chapter10_serving/scripts/run.sh`，确认 `chapter10_http_contract_test` 覆盖 token ID、文本输入、路由、准入失败、同步响应和资源释放，并用 `chapter10_async_service_test` 验证异步事件交付。本地已有 cpp-httplib 时，再运行 `bash code/chapter10_serving/scripts/run_cpp_httplib_loopback.sh`，检查 health、metrics、Completion 和 SSE 回环。
