# 10.8 对照生产推理服务架构

教学 `ServiceCore` 展示一个进程内的请求生命周期。生产框架保留相似对象，同时增加多进程工作进程、完整 API、分布式缓存、租户策略和故障恢复。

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
