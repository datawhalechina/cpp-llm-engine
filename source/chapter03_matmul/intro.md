# 03.0 构建矩阵乘法算子与计算后端

## 本章导读

Chapter02 已经能用张量视图找到一段数据。本章把两个连续二维视图送入矩阵乘法，先用 CPU 三重循环算出可手工复查的结果，再用相同的 M、N、K 和输出语义验证可选的 cuBLAS 路径。CPU 后端实现核心接口；cuBLAS 使用设备指针和 CUDA 流组成独立接口。Chapter04 将复用这里的形状检查和验证方法，独立组装线性层、注意力和前馈网络。

在 Transformer 中，一组词元特征可以写成 `X[T,D]`：`T` 是词元数，`D` 是每个词元的特征宽度。线性投影用 `X[T,D] × W[D,O]` 得到 `Y[T,O]`，Q/K/V 投影、Attention 输出投影和 FFN 都会重复这项计算。Chapter03 先用一个二维例子把形状、地址和计算方法讲清楚。

| 实现层次 | 主要对象 | 本章怎样验证 |
| --- | --- | --- |
| 数据对象 | 教学 `Matrix`、Chapter02 `TensorViewRef` | 行优先布局、连续性、偏移和生命周期 |
| 计算请求 | Core `MatmulRequest` | 保存三个缓冲区指针和 `M、K、N`；布局、容量与设备位置由调用约定保证 |
| 算子 | `MatMulOp`、张量适配器 | 输入校验、接收计算后端和成功后提交 |
| 计算后端 | `CpuReferenceMatmulBackend`、CUDA cuBLAS 扩展 | 在各自接口中执行相同形状语义 |
| 计算内核 | CPU 三重循环、`cublasSgemm` | 固定数值、跨后端容差和失败状态 |

| 本章新术语 | 先这样理解 | 首次解释 |
| --- | --- | --- |
| 算子（operator） | 接收输入、检查条件并发起一次计算的上层入口 | [`03.1 从算子入口发起计算`](./01_operator_base.md) |
| 计算后端（backend） | 决定在哪类设备、通过哪种实现执行请求 | [`03.1 算子、后端与内核`](./01_operator_base.md) |
| 计算内核（kernel） | 真正遍历数据并产生输出的底层函数 | [`03.3 CPU 参考实现`](./03_cpu_reference.md) |
| GEMV / GEMM | 矩阵乘向量 / 矩阵乘矩阵的执行形状 | [`03.4 GEMV、GEMM 与推理负载`](./04_gemv_gemm.md) |
| 算子融合（operator fusion） | 让相邻计算共享中间状态，减少内存往返和启动次数 | [`03.6 算子融合`](./06_operator_fusion.md) |

![Chapter 03 主图：矩阵乘法与计算后端](../assets/diagrams/chapter03-main.svg)

## 开始学习

先运行本章脚本：

```bash
bash code/chapter03_matmul/scripts/run.sh
```

脚本先打印矩阵乘法结果，再运行 CTest。看到 `value(0,0)=58`、`value(1,1)=154` 和全部测试通过后，按 CPU 主线继续阅读；有 NVIDIA GPU 时再进入 G 扩展。

| 路线 | 阅读顺序 | 先看代码 | 完成后能解释什么 |
| --- | --- | --- | --- |
| CPU 算子基础 | [`03.1`](./01_operator_base.md) → [`03.2`](./02_matmul_design.md) → [`03.3`](./03_cpu_reference.md) → [`03.4`](./04_gemv_gemm.md) | <a href="https://github.com/datawhalechina/cpp-llm-engine/blob/main/code/chapter03_matmul/src/cpu_kernel.cpp"><code>cpu_kernel.cpp</code></a>、<a href="https://github.com/datawhalechina/cpp-llm-engine/blob/main/code/chapter03_matmul/src/tensor_matmul_adapter.cpp"><code>tensor_matmul_adapter.cpp</code></a> | 张量视图怎样进入 CPU 循环，以及 Decode 与 Prefill 的矩阵形状差异 |
| G GPU 扩展 | 完成 03.4 后选读 [`03.5`](./05_cublas_implement.md) | <a href="https://github.com/datawhalechina/cpp-llm-engine/blob/main/code/cuda/src/cublas_matmul_backend.cpp"><code>cublas_matmul_backend.cpp</code></a> | 行优先矩阵怎样交给 cuBLAS，并与 CPU 结果比较 |
| M 多模态复用 | 完成 CPU 主线后查看[多模态学习计划](../guides/multimodal_learning_plan.md) | <a href="https://github.com/datawhalechina/cpp-llm-engine/blob/main/code/multimodal/src/vision_projector.cpp"><code>vision_projector.cpp</code></a> | 视觉线性层和投影层怎样复用矩阵乘法 |
| 工程选读 | [`03.6`](./06_operator_fusion.md) → [`03.7`](./07_runtime_backend_bridge.md) | Chapter04、Chapter05 和成熟框架入口 | 怎样判断融合边界，并在生产代码中定位算子实现 |

## 验证与下一步

本章完成的是小矩阵和公共视图上的算子验证。真实模型权重在线性层中的执行放在 Chapter04–05，届时复用本章的形状约定和数值检查方法。

CPU 算子基础完成后进入 [`Chapter 04`](../chapter04_attention/intro.md)，观察相同乘加公式怎样进入独立的教学线性层、注意力和前馈网络。量化权重的 GEMV 放在 Chapter05，请求组批与实现选择分别放在 Chapter08 和 Chapter09。下面两条命令分别检查默认 CPU 路径和可选 CUDA 路径。

| 路径 | 执行入口 | 通过条件 |
| --- | --- | --- |
| CPU 必做 | `bash code/chapter03_matmul/scripts/run.sh` | 固定结果、连续视图、失败后不覆盖输出全部通过 |
| CUDA 选做 | `CUDA_HOME=/usr/local/cuda-12.8 bash code/cuda/scripts/run.sh` | cuBLAS 与 CPU 三重循环的结果在容差内一致 |
