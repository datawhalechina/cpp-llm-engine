# GPU 六任务学习计划

这条路线用 TinyLlama 学习如何把 CPU 上已验证的计算迁移到单张 NVIDIA GPU：从设备内存和算子开始，再连接解码器、生成、缓存、调度与服务。

建议先完成 [CPU 学习计划](./cpu_learning_plan.md)的前四个阶段，理解加载、张量、算子和解码器；进入生成与服务时，再结合 CPU 计划的后两个阶段学习请求状态和多请求管理。

![GPU 六任务学习路线](../assets/diagrams/gpu-six-task-learning-route.svg)

## 六个阶段

| 阶段 | 阅读入口 | 重点理解与检查 |
| --- | --- | --- |
| 1. 配置 CUDA 环境 | [CUDA 安装与配置](./setup_cuda.md)、[F03 CUDA 基础](../foundation/03_cuda_environment_basics.md) | 驱动、开发工具包和编译器怎样配合；能编译并运行设备测试 |
| 2. 管理设备资源与执行 | [F12 CUDA 资源与异步执行](../foundation/12_cuda_resource_lifecycle.md) | 谁拥有设备内存、操作在哪条流上执行、何时同步与释放；工作区如何复用 |
| 3. 迁移核心算子 | [Chapter03](../chapter03_matmul/README.md)、[Chapter04](../chapter04_attention/README.md)、[Chapter05](../chapter05_quantization/README.md) | 矩阵乘法、量化线性层、位置编码与注意力的设备实现；结果与 CPU 参考对照 |
| 4. 运行真实解码器 | [04.5 真实模型接入](../chapter04_attention/05_real_model_integration.md) | 从单层进入 TinyLlama 完整 22 层；共享模型权重，各请求独立保存位置和 K/V，数值误差满足容差 |
| 5. 组织生成、批次与缓存 | [Chapter06](../chapter06_generation/README.md)、[Chapter07](../chapter07_kv_cache/README.md)、[Chapter08](../chapter08_scheduling/README.md) | 生成循环推进请求，缓存按执行结果提交或回滚，调度器选择批次；核对请求隔离和批量结果 |
| 6. 测量并提供服务 | [Chapter09](../chapter09_performance/README.md)、[Chapter10](../chapter10_serving/README.md) | 服务组织完整响应、流式输出、取消与终态回收；固定负载比较耗时，并用性能剖析定位原因 |

设备资源与算子的运行命令见 [CUDA 代码说明](https://github.com/datawhalechina/cpp-llm-engine/blob/main/code/cuda/README.md)，真实解码器、生成和服务入口见[引擎代码说明](https://github.com/datawhalechina/cpp-llm-engine/blob/main/code/engine/README.md)。先核对正确性，再按 Chapter09 的方法比较性能。

## 按需补充与进阶

理解 TinyLlama 的完整路径后，可用 Qwen3 对照 Q/K 归一化与旋转位置编码的不同排列方式，再用 DeepSeek-V2-Lite 学习低秩注意力缓存（MLA）、权重吸收和混合专家（MoE）的设备执行。各模型的运行范围见[模型支持说明](../reference/model_support.md)。

图文输入沿[多模态学习计划](./multimodal_learning_plan.md)继续，性能实验的原始数据和适用范围查[实验资产索引](../reference/experiment_assets.md)。
