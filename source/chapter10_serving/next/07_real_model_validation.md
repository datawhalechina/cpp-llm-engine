# 10.7 用真实模型分层验证服务

确定性执行器适合覆盖状态机，真实模型用于确认模型装配、请求隔离和协议写回能够组成完整服务。TinyLlama 与 Qwen3 覆盖稠密模型，Qwen1.5-MoE 覆盖动态准入与专家分组，DeepSeek-V2-Lite 覆盖 MLA-MoE；它们复用同一组服务核心（`ServiceCore`）、Chapter08 调度器和协议适配器。

## 真实对象怎样组装

| 生命周期 | 对象 | 验证事实 |
| --- | --- | --- |
| 进程启动 | 分词器、共享模型、执行器工厂（Factory） | 权重只加载一次 |
| 请求创建 | 独立执行器与执行上下文（Context） | 词元历史和 K/V 不串请求 |
| 服务执行 | ServiceCore → Chapter08 → 批执行器 | 固定参考词元、批量调用与阶段一致 |
| HTTP 写回 | JSON 或 SSE | 词元顺序和停止原因正确 |
| 请求终态 | 释放 | 私有 Context、请求 K/V 引用和该请求条目退出；共享前缀按独立所有权保留 |

## 四层验证回答不同问题

| 层级 | 主要入口 | 能证明什么 | 仍需单独验证什么 |
| --- | --- | --- | --- |
| 服务核心 | 真实模型冒烟测试 | Factory、Context、双请求组批和生命周期能够协作 | 网络协议与套接字行为 |
| 协议适配 | Adapter/HTTP 接口约定测试 | Completion、SSE、错误映射和指标字段正确 | 真实网络并发与性能 |
| 套接字回环 | HTTP 服务 `--check` | 当前入口声明的输入、连接、数据块和终态计数贯通 | 文本分词、事件顺序及隔离需查看各入口具体断言 |
| 设备与模型扩展 | CUDA、多模态或 MoE 服务入口 | 上层生命周期可复用，模型私有数据面保持隔离 | 对应设备上的性能收益 |

每层都先检查固定输出或容差，再检查请求间 Context/K/V 隔离、批量调用计数和终态资源归还。性能数字使用 Chapter09 的负载、环境和正确性字段归档；服务页只说明这些结果对应哪一层能力。

检查不同停止长度时，先验证短请求完成后执行器已释放、长请求仍可继续，再补入新请求。分别核对正常完成和取消的计数、每个 Context 的最终位置，以及批次收缩后的继续生成。SmolVLM 的设备生命周期入口采用显式测试停止词元；另有进程内异步 HTTP 验收，分别核对 3/8 词元响应、SSE 事件与先短后长的执行器释放。执行层补位、HTTP 响应与真实网络分层记录，模型自然 EOS 也需独立证据。

完整 HTTP 补位进一步让第三个图片请求在长请求结束前完成准备并加入调度，检查它与长请求实际共同解码。当前[补位验收](../../reference/experiment_assets.md#val-mm-cuda-19)用条件变量固定这个交接顺序，避免依赖图片处理速度；受控暂停用于验证接口，真实网络和性能重叠仍由各自负载测量。

## 运行代表性验收

确认 TinyLlama GGUF 已存在后，运行默认 CPU 套接字验收：

```bash
bash code/engine/scripts/run_real_http_server.sh --check
```

该脚本顺序发送固定 `prompt_tokens`，检查完整响应的参考序列、SSE 中参考词元及结束标记出现、累计计数正确。事件严格顺序、重复检查、文本分词和并发 Context/K/V 隔离由各自组件或模型服务测试提供证据；高并发吞吐进入 Chapter09 的负载实验。

其他模型和设备使用相同验证层次，但替换执行器工厂、分词器、固定参考结果或设备 Context。Qwen3、Qwen1.5-MoE、DeepSeek-V2-Lite、CUDA 与 SmolVLM 的当前入口统一维护在[代码 README](https://github.com/datawhalechina/cpp-llm-engine/blob/main/code/chapter10_serving/README.md#运行与验证)，能力边界查看[模型支持矩阵](../../reference/model_support.md)，机器相关结果查看[实验资产索引](../../reference/experiment_assets.md)。

## 阅读验收结果

看到 `PASS` 后仍要确认它属于哪一层：Adapter 测试不包含真实 socket，顺序请求不等于并发组批，请求级 CPU 线程重叠也不等于张量组批。下一节用[混合图文请求对照表](./08_framework_comparison.md#混合图文请求怎样进入和退出批次)追踪这些对象在 vLLM、SGLang、TensorRT-LLM 和 DeepInfer 中怎样组织。
