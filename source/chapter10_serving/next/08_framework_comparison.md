# 10.8 对照生产推理服务架构

教学 `ServiceCore` 展示一个进程内的请求生命周期。对照生产框架时，先跟踪输入准备、每步调度和终态回收，再查看哪些 API、工作进程、缓存与故障处理属于引擎本身，哪些由部署组件提供。

## 对象映射

| 教学对象 | llama.cpp server | vLLM | SGLang |
| --- | --- | --- | --- |
| Transport | HTTP server 与连接写回 | API server 的 ASGI server | HTTP server |
| Adapter 与输入处理 | endpoint、tokenization | OpenAI API server 的协议、分词和媒体加载 | TokenizerManager |
| admission/waiting | slot 分配与状态 | EngineCore request | Scheduler request |
| Chapter08 Scheduler | slot 推进 | V1 Scheduler | SRT Scheduler |
| Executor/Context | model/context | worker/model runner | model worker |
| K/V 所有权 | context KV | KV cache manager | radix/prefix cache |
| metrics | timings/server metrics | serving metrics | scheduler/server metrics |

Python 服务常用 FastAPI 或 Starlette 定义路由、解析请求并输出流式事件，对应本章的 Adapter；Uvicorn、Hypercorn 等 ASGI Server 承担监听、连接和字节传输，对应 Transport。vLLM 的 API Server 还负责分词与多模态媒体加载，再把请求发送给包含 Scheduler 和 K/V 管理器的 Engine Core；SGLang 使用 TokenizerManager 连接 HTTP 请求、Scheduler 与 DetokenizerManager。它们都把协议输入、请求调度和模型执行分层，但进程边界与本教程的单进程结构不同。

## 混合图文请求怎样进入和退出批次

沿用 [10.5 的并发分层](./05_concurrency_batching.md)，观察一个具体过程：两个图文请求共同运行，短请求先结束，长请求继续，新请求随后加入。视觉输入准备和语言 Decode 分别组批，请求 ID、位置与 K/V 引用则始终按请求管理。

| 框架 | 输入准备与每步组批 | 完成、取消与资源回收 | 阅读时重点检查 |
| --- | --- | --- | --- |
| [vLLM](../../reference/ecosystem/production_frameworks.md#vllm) | 多模态 Processor 建立图片与提示词占位的对应关系；EngineCore 驱动 Scheduler 和模型执行器 | 模型输出更新请求状态；结束或中止的请求进入清理流程，存活请求继续参与后续调度 | 输入处理、调度状态和模型侧清理如何按请求 ID 对应 |
| [SGLang](../../reference/ecosystem/production_frameworks.md#sglang) | 常见 Python 服务路径由 TokenizerManager 准备输入，Scheduler 组织执行，DetokenizerManager 处理输出 | 批结果处理逐个判断请求是否结束，并处理缓存引用、资源回收和流式输出 | 前缀缓存保留哪些内容，结束请求如何退出执行集合 |
| [TensorRT-LLM](../../reference/ecosystem/production_frameworks.md#tensorrt-llm) | Executor 接收独立 Request，按迭代进行运行中组批；PyTorch 后端区分容量选择与微批次选择 | 请求可独立取消；响应携带请求 ID 与结束标记，Executor 管理请求侧清理 | 容量预算、实际执行批次和逐请求响应如何分工 |
| [DeepInfer](../../reference/ecosystem/production_frameworks.md#deepinfer) | LLMEngine 配合 C++ Scheduler 管理序列集合，并将 CPU 调度与设备执行重叠 | 引擎提供中止序列和清理多模态资源的路径；在线服务公开范围见项目卡 | Python 引擎与 C++ 调度器如何分工，内部接口怎样接到外部服务 |
| 本教程 | 请求准备收集器构造图文执行器，AsyncServiceLoop 办理提交，ServiceCore 与 Chapter08 推进批次 | 正常完成、取消、超时和失败分别计数，再释放请求私有 Context；共享权重和工作区保留 | 用 CPU 默认测试与真实 CUDA 验收核对词元、位置、响应归属和释放 |

请求结束时，归还的是该请求持有的资源或引用。共享权重、可复用工作区以及按策略保留的前缀或视觉缓存，可以继续存在；因此“请求已经释放”不等于“整个缓存清空”或“显存立即归还给驱动”。具体所有权沿项目卡中的缓存与多模态资料继续追踪。

本教程的[完整 HTTP 补位验收](../../reference/experiment_assets.md#val-mm-cuda-19)用条件变量固定“短请求释放、长请求继续、第三请求准备并提交”的顺序，检查接口和状态隔离。生产运行则按输入就绪情况与资源预算推进；是否能让准备与计算有效重叠，需要独立负载测量。下一步阅读源码时，应分开检查请求容量、媒体准备预算、执行批次和缓存引用，而不是只寻找一个总的 batch 参数。

## 教学实现与生产实现

| 问题 | 生产系统增加的对象 | 工程影响 |
| --- | --- | --- |
| API 与推理引擎分进程 | IPC、序列化、引擎客户端 | 取消和流式事件跨进程传递 |
| 多 GPU/多节点执行 | distributed executor、worker group | 资源与失败域扩大 |
| 多租户和优先级 | policy、quota、preemption | admission 与 Scheduler 策略分离 |
| 前缀与分层缓存 | prefix index、host/remote cache | 生命周期不再等同单请求 |
| 生产观测 | 直方图、链路追踪、请求日志 | 指标基数与隐私处理 |

## 继续阅读源码

阅读时先跟踪一条请求如何进入推理引擎、获得 K/V、产生首词元并在取消后释放资源，再观察 API 进程和模型 Worker 分开后这些事件如何跨进程传递。

| 项目卡 | 本章使用它回答什么 |
| --- | --- |
| [llama.cpp](../../reference/ecosystem/local_and_delivery.md#llama-cpp) | 单机 server 如何组织 slot、Context 和流式输出 |
| [vLLM](../../reference/ecosystem/production_frameworks.md#vllm) | API server、EngineCore 和 model runner 怎样分工 |
| [SGLang](../../reference/ecosystem/production_frameworks.md#sglang) | tokenizer manager、Scheduler 和 radix cache 怎样交接 |
| [TensorRT-LLM](../../reference/ecosystem/production_frameworks.md#tensorrt-llm) | Executor、Worker 和多 GPU 执行怎样扩展故障域 |
| [DeepInfer](../../reference/ecosystem/production_frameworks.md#deepinfer) | 引擎内部异步调度、序列中止与外部服务部署如何区分 |
