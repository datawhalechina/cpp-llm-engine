# 推理引擎系统与执行架构

请求路径说明输入怎样经过服务、调度和模型执行，后端路径说明同一算子怎样在 CPU 与 GPU 上实现。遇到状态或资源问题时先沿请求路径定位，遇到数值或性能问题时再沿后端路径定位。

## 训练、推理与服务怎样衔接

系统边界由职责决定，与实现语言无关。训练框架产出模型，推理引擎执行模型，推理服务持续接收、调度并返回请求。

| 系统 | 主要输入 | 核心职责 | 典型输出 |
| --- | --- | --- | --- |
| 训练框架 | 数据、模型定义、优化目标 | 自动求导、优化器、训练和检查点 | 权重与配置 |
| 推理引擎 | 权重、词元、运行配置 | 前向计算、K/V、采样、调度和设备执行 | 词元、logits、运行指标 |
| 推理服务 | 请求、模型实例、资源预算 | 准入、并发、流式输出、协议和观测 | API/SSE 响应与服务指标 |
| 本教程 | 真实模型基线与最小 C++ 契约 | 连接加载器、算子、解码器、运行时和服务核心 | 可读、可改、可验证的单机实现 |

教程提供可运行的单机 CPU 主线和单卡 CUDA 扩展。多进程、模型并行、预填充/解码分离和集群服务用于成熟框架对照。

## 请求经过哪些阶段

| 阶段 | 主要对象 | 输入与输出 | 对应章节 |
| --- | --- | --- | --- |
| 输入处理 | Tokenizer、ModelConfig、ModelLoader | 文本和模型文件 → 词元、配置与权重 | Chapter00–01 |
| 数据与计算 | Tensor、Operator、Backend、Decoder | 词元与权重 → hidden state、logits | Chapter02–05 |
| 生成运行时 | Request、Context、Executor、Runtime | prompt → Prefill、Decode 和生成词元 | Chapter06 |
| 缓存与调度 | BlockTable、Paged K/V、Scheduler | 多请求状态 → 本步执行计划 | Chapter07–08 |
| 验证与归因 | Golden、Benchmark、ProfileRecord | 执行结果 → 正确性与性能证据 | Chapter09 |
| 服务接入 | ServiceCore、HTTP Adapter、ResponseWriter | 外部请求 → Completion 或 SSE | Chapter10 |

下图连接 Chapter06–10 的运行对象，并把 Chapter09 放在横向证据层。阅读时区分“谁选择工作”“谁推进请求”“谁保存状态”和“谁执行计算”。

![Chapter06 到 Chapter10 请求生命周期知识图谱](../assets/diagrams/runtime-system-knowledge-map.svg)

系统中的核心调用顺序如下：

```text
ServiceCore
  -> Scheduler
    -> Runtime
      -> Executor
        -> Model + Context
          -> Operator
            -> Backend / Kernel
```

| 对象 | 保存或决定什么 | 主要落点 |
| --- | --- | --- |
| Storage、Tensor View | 保存数据，并用 shape、stride 和 offset 描述观察方式 | Chapter01–02 |
| Model | 模型配置、只读权重和 Context 创建规则 | Chapter01、`code/model` |
| Context | 当前请求位置、分层 K/V 和执行状态 | Chapter04、`code/model` |
| Operator | MatMul、Attention、Norm 等数值语义和输入输出约束 | Chapter03–05 |
| Backend | 同一 Operator 的 CPU、CUDA、库或融合实现 | Chapter03、05、`code/cuda` |
| Request、TokenHistory | 保存请求状态、已提交词元和停止条件 | Chapter06 |
| Executor | 把 Runtime 的 Prefill/Decode 调用适配到 Model 与 Context | Chapter06、`code/engine` |
| 生成运行时（`Runtime`） | 提交预填充/逐词元解码、采样结果和单请求终态 | Chapter06 |
| BlockTable、Paged K/V | 映射逻辑位置与物理块，并支持预留、提交和回滚 | Chapter07 |
| Scheduler | 根据请求状态和资源预算选择本步候选 | Chapter08 |
| EvidenceRecord | 记录负载、环境、样本和比较结论 | Chapter09 |
| ServiceCore | 管理准入、取消、超时和统一释放 | Chapter10 |
| HTTP Adapter、ResponseWriter | 把协议请求转换为服务调用并输出同步或流式响应 | Chapter10 |

## CPU 主线与 GPU 扩展

教程先用 CPU 固定正确性和接口，再在稳定算子与数据边界下接入 GPU。ServiceCore、Scheduler、Runtime、Model 和请求 Context 继续共享；后端、计算核、Tensor Storage 与工作区根据设备分叉。多模态在解码器前增加图片处理，并把统一嵌入序列交给已有 CPU 或 GPU 路径。

![推理引擎 CPU 主线与 GPU 扩展架构](../assets/diagrams/inference-engine-cpu-gpu-architecture.svg)

| 层 | 共同职责 | CPU 实现 | GPU 实现 |
| --- | --- | --- | --- |
| Core Contract | Shape、Status、所有权与解码器执行语义 | 固定跨章接口 | 保持同一语义 |
| Operator | MatMul、Linear、Attention 的输入输出契约 | 调用 CPU 后端 | 调用 CUDA 后端 |
| Backend | 选择具体执行路径 | 参考实现、融合、SIMD、线程 | cuBLAS、自定义 CUDA 计算核 |
| Kernel | 完成局部数值计算 | 标量、AVX2、线程并行 | GEMV、GQA、RoPE、归约与融合 |
| Decoder | 组合 Embedding、Attention、FFN 和 K/V | CPU 可运行实现 | 复用结构并替换计算路径 |
| Runtime | Prefill、Decode、Sampling 和 Request | 完整主线 | 复用请求推进语义 |

GPU 公共层把设备资源、Tensor、工作区、执行上下文和计算后端组合在一起。执行上下文持有 stream、库 handle 和临时显存，上层算子通过公共接口提交计算，不直接管理设备分配。当前实现对象与验证入口统一查阅 <a href="https://github.com/datawhalechina/cpp-llm-engine/blob/main/code/cuda/README.md"><code>code/cuda/README.md</code></a>。

## 策略怎样分配到 CPU 与 GPU

请求选择、资源所有权、状态提交和失败回滚先建立平台无关或 CPU 可运行语义；设备内存访问、并行归约和计算核融合再由 CUDA 后端实现。

| 策略 | CPU 或平台无关部分 | GPU 部分 | 教程落点 |
| --- | --- | --- | --- |
| Continuous Batching | 步骤计划、词元/块预算、终态和回滚 | 执行张量批次 | Chapter08；证据查实验资产 |
| Paged K/V | BlockTable、预留、提交、裁剪和回收 | 分页数据与按页表读取的 GQA | Chapter07–08 |
| FlashAttention | 三阶段参考结果与分块在线 Softmax | tile、片上存储、Warp 归约与融合计算核 | Chapter04 原理、Chapter09 A/B |
| Radix Cache | 前缀树、估算/采用、共享块引用和释放 | 复用命中页表读取 K/V | Chapter07 缓存、Chapter08 排序 |
| 推测解码 / MTP | Chapter06 定义候选、接受规则、停止与请求回滚；Chapter07 管理 Draft/Target K/V | 批量验证多个候选词元，Chapter08 再组织多请求验证批次 | 扩展路线：先固定 CPU 语义与接受结果 |
| MLA | 压缩 K/V、位置编码分支、分页事务与三阶段参考结果 | CUDA 三阶段 MLA、分页压缩载荷、直接页表读取与分块 Tensor Prefill | Chapter04、07；模型状态查模型能力表 |
| Prefill/Decode 分离 | 实例角色、路由和 K/V 传输协议 | 各实例的阶段执行 | 集群扩展；单机 Chapter08 提供调度接口坐标 |
| 分布式执行 | 拓扑、全局请求状态、故障语义和通信契约 | Tensor/Pipeline/Expert Parallel、跨节点 K/V 与集合通信 | 独立扩展；复用单机请求与资源契约 |

模型路径的完成状态见[模型能力表](./model_support.md)，正确性和性能数字见[实验资产](./experiment_assets.md)。

## 跨层接口怎样交接

`code/core` 提供跨章共享的数据规则和错误语义，各章保留自己的教学对象。接口只传递相邻层真正需要的状态：Operator 不拥有请求，Scheduler 不解释 K/V 数值，Transport 不直接调用模型计算。

| 交接点 | 稳定约束 |
| --- | --- |
| Tensor view | Chapter02 提供 shape、stride、storage offset、dtype 与 device 布局约定 |
| MatMul | Chapter03 通过 `MatmulRequest`、`MatmulBackend` 和 `Status` 接入 CPU 参考实现 |
| Quantized Linear | Chapter05 通过 `LinearRequest` 和后端策略接入标量、AVX2 与 CUDA |
| Decoder | Chapter04 教学层和 `code/model` 真实模型共同适配结构与执行接口 |
| Runtime 资源 | Chapter07–10 通过事务、BatchRunner 和 ServiceCore 交接请求状态 |

## 何时进入分布式扩展

先完成单机服务的异常、取消、容量和资源回收验证，再在独立扩展路线建立分布式教程；当前 Chapter01–10 继续承担可在单机完成的主线。分布式正文应随首个可复现的双进程实验一起建立，避免只有部署名词而没有运行与验收。

| 建设顺序 | 新增学习对象 | 复用哪些章节 | 首个验收 |
| --- | --- | --- | --- |
| 1. CPU 双进程语义 | 消息、进程身份、请求代次、超时与失败传播 | Foundation、Chapter06/10 | 两进程请求正常完成，断开后只有一个终态且资源可回收 |
| 2. 最小阶段分离 | Prefill/Decode 实例角色、K/V 导出导入与位置交接 | Chapter07/08/10 | 同一历史的分离结果对齐单进程参考，传输失败可终止请求 |
| 3. 多 GPU 执行 | 张量并行、流水线并行、专家并行及集合通信 | Chapter03–05、08 | 先验证小算子分片与通信，再连接模型并记录通信开销 |
| 4. 集群服务 | 路由、全局容量与故障恢复 | Chapter09/10 | 按负载验证正确性、尾延迟与回收，而不只验证启动成功 |

这些是后续建设顺序，不是当前运行能力。推测解码可以先在单机建立 Chapter06 的候选接受语义；分布式与多模态也可分别扩展，待单机图片请求交接稳定后再研究编码器与语言阶段分离。

运行与验收命令统一由[使用说明](https://github.com/datawhalechina/cpp-llm-engine/blob/main/USAGE.md)和各章代码 README 维护；实现问题按 [Reference 首页](./README.md)分流。成熟框架怎样实现这些对象，进入[推理生态项目索引](./ecosystem/README.md)；图片输入怎样接入同一执行路径，见[多模态扩展教程](../extensions/multimodal/intro.md)。
