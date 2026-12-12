# CPU 六任务学习计划

这条路线用 TinyLlama 串起模型加载、张量、解码器、生成、缓存、调度与服务。每个阶段先理解数据和状态怎样变化，再用章节示例与测试核对。

![CPU 六任务学习路线](../assets/diagrams/cpu-six-task-learning-route.svg)

## 六个阶段

| 阶段 | 阅读入口 | 重点理解与检查 |
| --- | --- | --- |
| 1. 运行真实模型 | [Chapter00](../chapter00_quickstart/README.md) | 模型文件、分词器和生成的关系；能在 CPU 上生成文本 |
| 2. 加载模型输入 | [Chapter01](../chapter01_tensor_loader/README.md) | 文本变成词元，文件变成配置和权重；错误输入得到明确处理 |
| 3. 实现张量与算子 | [Chapter02](../chapter02_tensor_ops/README.md)、[Chapter03](../chapter03_matmul/README.md) | 存储、视图、布局与矩阵乘法；小输入能手工复算 |
| 4. 运行真实解码器 | [Chapter04](../chapter04_attention/README.md)、[Chapter05](../chapter05_quantization/README.md) | 注意力、前馈网络和量化权重怎样共同计算；数值结果与参考实现对照 |
| 5. 组织生成与多请求 | [Chapter06](../chapter06_generation/README.md)、[Chapter07](../chapter07_kv_cache/README.md)、[Chapter08](../chapter08_scheduling/README.md) | 推进请求状态，分配 K/V，选择批次；请求隔离、失败回滚与资源释放 |
| 6. 测量并提供服务 | [Chapter09](../chapter09_performance/README.md)、[Chapter10](../chapter10_serving/README.md) | 用相同负载比较性能；通过 HTTP/SSE 观察响应、取消与终态 |

各章代码说明提供运行命令与预期结果，常用入口见[使用说明](https://github.com/datawhalechina/cpp-llm-engine/blob/main/USAGE.md)。组件测试使用小输入；真实模型对照需要准备 GGUF。

## 按需补充与进阶

C++、构建、所有权或并发基础不熟时，按[Foundation](../foundation/intro.md)补充相应知识与练习。

首轮沿 TinyLlama 理解完整数据流，再按结构差异选择 Qwen3、Qwen1.5-MoE 或 DeepSeek-V2-Lite；模型范围见[模型支持说明](../reference/model_support.md)。CPU 标量实现是共同参考，AVX2 属于 x86 上的可选优化，CUDA 与多模态则分别扩展执行后端与输入路径。
