# 06.0 构建单请求生成核心

本章把一次模型前向组织成完整的生成过程：预填充处理提示词元，逐词元解码延续序列，采样器选择输出，请求状态记录进度与停止原因。

![单请求的预填充、解码、采样与输出](../assets/diagrams/chapter06-generation-core.svg)

先用固定候选分数理解状态推进，再接入真实模型。CPU、CUDA 和图文输入复用同一生成循环；缓存、调度与服务怎样协作，见 [06.1 跨章协作](./01_request_contract.md#跨章协作)。

## 正文目录

| 页面 | 核心问题 |
| --- | --- |
| [06.1 请求状态与模型调用](./01_request_contract.md) | 请求、执行器和上下文分别保存什么 |
| [06.2 预填充与逐词元解码](./02_prefill_decode.md) | 两种调用怎样产生候选分数并推进模型位置 |
| [06.3 单请求生成循环](./03_single_request_loop.md) | 模型调用、采样与停止判断怎样组成循环 |
| [06.4 请求生命周期](./04_request_lifecycle.md) | 正常结束、取消、超时与失败怎样改变状态 |
| [06.5 采样与停止](./05_sampling_stop.md) | 怎样选择下一词元并判断是否继续 |
| [06.6 单请求 K/V](./06_single_request_kv_semantics.md) | 词元历史与模型 K/V 怎样对应 |
| [06.7 流式输出与错误](./07_streaming_errors.md) | 词元提交、回调和失败处理的顺序是什么 |
| [06.8 真实模型生成](./08_real_tinyllama_generation.md) | 不同模型怎样接入同一生成流程 |
| [06.9 框架对照](./09_framework_comparison.md) | 成熟框架怎样组织生成与模型执行接口 |

代码结构、源码索引与运行入口见[本章代码说明](https://github.com/datawhalechina/cpp-llm-engine/blob/main/code/chapter06_generation/README.md)。
