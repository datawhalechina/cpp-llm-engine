# 06.9 对照成熟框架的生成核心

## 对象映射

Chapter06 只比较单请求生成核心：输入怎样进入模型、Prefill/Decode 怎样推进、采样结果怎样成为输出。KV 分页、跨请求调度和网络服务分别在 Chapter07、Chapter08 和 Chapter10 对照。

| 教程对象 | llama.cpp | vLLM | TensorRT-LLM | 阅读问题 |
| --- | --- | --- | --- | --- |
| `Request` | sequence/slot 的请求状态 | request/sequence data | executor request | 输入、输出和终态保存在哪里 |
| `RequestModelExecutor` | model context 与 decode API | model runner | runtime execution context | 单请求模型状态由谁持有 |
| `Runtime::generate` | decode loop | EngineCore 执行链的一部分 | Executor 执行链的一部分 | Prefill、采样和 Decode 怎样衔接 |
| `Sampler` | sampling 参数与实现 | sampler/model output | decoding 配置 | logits 决策是否与模型执行分离 |
| `TokenCallback` | token output callback | engine output | response/iteration result | 词元在什么时刻对上层可见 |

## 教学实现与生产实现

### 四个框架怎样推进一次生成

下表按 2026-12-05 的公开实现核对。框架中的生成循环通常和多请求调度协作；本章只追踪单个请求的输入、采样与输出。

| 框架与来源 | 生成链怎样组织 | 回到教程检查什么 |
| --- | --- | --- |
| [vLLM EngineCore](https://github.com/vllm-project/vllm/blob/main/vllm/v1/engine/core.py) | 调度结果交给模型执行器，模型输出再更新请求进度并交给输出处理 | Executor 提交了哪些位置，哪些词元已经成为请求正式输出 |
| [SGLang 调度运行时](https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/managers/scheduler.py) | 请求批次进入模型运行器，批结果处理负责停止检查、流式输出与资源交接 | 模型步、采样结果与请求终态怎样分开，结束后还能保留哪些输出 |
| [TensorRT-LLM Executor](https://nvidia.github.io/TensorRT-LLM/advanced/executor.html) | 入队返回请求 ID，调用方等待完整或流式响应，也可取消请求 | 生成状态由谁持有，结果响应与底层执行上下文何时结束 |
| [DeepInfer LLMEngine](https://github.com/deepseek-ai/DeepInfer/blob/main/deepinfer/engine/llm_engine.py) | Python 引擎连接 C++ 调度、模型 Worker、采样和输出，并对仍被读取的步结果延后释放 | 异步执行后，输出可见与临时资源可回收为什么是两个时刻 |

推测解码在上述框架中有各自的候选生成与验证路径，例如 [vLLM 的推测解码](https://docs.vllm.ai/en/latest/features/spec_decode/)和 [SGLang 的推测解码](https://docs.sglang.io/docs/advanced_features/speculative_decoding)。它一次验证多个候选，再决定接受多少词元；本教程当前的普通多词元生成则循环执行单步解码，两者应分别阅读。后续候选接受与停止规则放在 Chapter06，K/V 回滚放在 Chapter07，跨请求验证组批放在 Chapter08。

教程把单请求状态和调用顺序写成直接的 C++ 对象，便于逐步检查。成熟系统还要处理异步执行、设备队列、多个采样参数、结构化输出和跨进程结果传递。

| 工程问题 | Chapter06 的处理 | 成熟系统增加的机制 |
| --- | --- | --- |
| 模型状态 | 每个执行器持有一份请求 Context | Worker、设备执行上下文和异步生命周期 |
| 采样 | 确定性 Greedy | temperature、top-k、top-p、约束解码 |
| 输出 | 同步 token callback | 异步队列、序列化和客户端背压 |
| 错误 | Request 进入稳定终态 | Worker 故障、重试、跨进程错误映射 |
| 资源 | 只描述单请求语义 | KV allocator、抢占和容量预算 |

生产系统沿用单请求生成核心的结果语义：分页 K/V 改变存储方式，调度器改变请求选择，服务层改变接入方式，同一请求的词元顺序和停止规则保持一致。

## 继续阅读源码

- [llama.cpp 生态卡](/reference/ecosystem/local_and_delivery#llama-cpp)：从模型 Context 和本地 decode loop 观察最小运行时。
- [vLLM 生态卡](/reference/ecosystem/production_frameworks#vllm)：先看 EngineCore 与 model runner，KV manager 和 Scheduler 留到后续章节。
- [TensorRT-LLM 生态卡](/reference/ecosystem/production_frameworks#tensorrt-llm)：观察 C++ Runtime、执行上下文和 Executor 的关系。
- [SGLang 生态卡](/reference/ecosystem/production_frameworks#sglang)：本章只看 Runtime 请求推进，Radix Cache 与 LPM 分别放到 Chapter07/08。

## 验证与衔接

```bash
bash code/chapter06_generation/scripts/run_generation_core.sh
```

Request 契约测试验证终态，Generation component 验证 Prefill、Decode、停止和回调顺序；这些结果对应成熟框架在调度与缓存之外仍需保持的单请求语义。[`Chapter07`](../../chapter07_kv_cache/next/intro.md) 将在不改变这些语义的前提下，把模型 K/V 放入分页物理块。
