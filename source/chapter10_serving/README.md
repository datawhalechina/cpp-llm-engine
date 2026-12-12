# 10.0 把推理运行时变成持续服务

本章让多个请求通过统一接口进入推理实例，串起输入准备、容量检查、调度、HTTP/SSE 输出与资源释放，并处理正常结束、取消、超时和失败。

![服务请求从准入、执行到终态释放](../assets/diagrams/chapter10-serving.svg)

网络连接负责接收与返回数据，后台服务循环推进请求，模型批执行合并计算。正文沿这三类工作解释服务对象与并发方式。

## 正文目录

| 页面 | 核心问题 |
| --- | --- |
| [10.1 服务核心与准入](./01_service_core.md) | 请求怎样进入等待和运行集合 |
| [10.2 终态释放](./02_terminal_release.md) | 请求结束后怎样归还执行器与缓存引用 |
| [10.3 输入准备与完整响应](./03_transport_completion.md) | HTTP 输入怎样转换为模型请求并返回结果 |
| [10.4 SSE 与断连](./04_sse_disconnect.md) | 怎样持续发送词元，并处理断连与写回失败 |
| [10.5 并发与组批](./05_concurrency_batching.md) | 异步接入、请求线程和张量组批有什么区别 |
| [10.6 可观测性](./06_observability.md) | 怎样用计数和耗时观察请求生命周期 |
| [10.7 真实模型验证](./07_real_model_validation.md) | 怎样分别检查协议、网络与模型接入 |
| [10.8 框架对照](./08_framework_comparison.md) | 成熟框架怎样组织服务与混合请求生命周期 |

代码结构、源码索引与运行入口见[本章代码说明](https://github.com/datawhalechina/cpp-llm-engine/blob/main/code/chapter10_serving/README.md)。
