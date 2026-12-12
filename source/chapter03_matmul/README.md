# 03.0 构建矩阵乘法算子与计算后端

矩阵乘法反复出现在注意力投影和前馈网络中。本章从连续二维视图出发，用 CPU 三重循环解释形状、地址和乘加，再与 cuBLAS 的 GPU 实现对照。

![Chapter 03 主图：矩阵乘法与计算后端](../assets/diagrams/chapter03-main.svg)

算子负责检查输入并发起计算，后端选择执行方式，内核遍历数据并产生输出。相同数学语义可以由不同设备实现；数据布局、接口和结果误差需要分别核对。

## 正文目录

| 页面 | 核心问题 |
| --- | --- |
| [03.1 算子、后端与内核](./01_operator_base.md) | 一次计算怎样分配调用与执行职责 |
| [03.2 矩阵乘法设计](./02_matmul_design.md) | 形状、行优先布局和输出写回怎样约定 |
| [03.3 CPU 实现与验证](./03_cpu_reference.md) | 三重循环怎样计算每个输出元素 |
| [03.4 GEMV、GEMM 与推理负载](./04_gemv_gemm.md) | 矩阵乘向量与矩阵乘矩阵分别对应哪些推理形状 |
| [03.5 cuBLAS 后端](./05_cublas_implement.md) | 行优先矩阵怎样交给 GPU 计算库 |
| [03.6 算子融合](./06_operator_fusion.md) | 合并哪些计算可以减少中间存储与启动开销 |
| [03.7 成熟框架算子分层](./07_runtime_backend_bridge.md) | 实际引擎怎样组织算子、后端与内核 |

代码结构、源码索引与运行入口见[本章代码说明](https://github.com/datawhalechina/cpp-llm-engine/blob/main/code/chapter03_matmul/README.md)。
