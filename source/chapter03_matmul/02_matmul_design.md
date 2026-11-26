# 03.2 固定矩阵形状、布局与写回边界

两个矩阵能够相乘，需要满足 `lhs.cols == rhs.rows`。代码还要知道数据地址、行优先步长和输出位置，才能把数学公式变成一次安全的内存访问。

模型 Linear 按 [`F-LINEAR-01`](../reference/formulas.md#f-linear-01) 保存权重 `W_model[N,K]`，计算 `Y = X × W_model^T`。本章通用 MatMul 接口直接接收已经转置到计算方向的右操作数，因此 `lhs = X[M,K]`、`rhs = W_model^T[K,N]`，计算 `output = lhs × rhs`。后文的 `rhs` 指接口右操作数，不再指模型文件中的原始权重布局。

## 先固定输入和输出形状

本章使用连续行优先布局：

```text
左输入 [M,K]，步长 [K,1]
右输入 [K,N]，步长 [N,1]
输出   [M,N]，步长 [N,1]
```

二维视图中第 `row` 行、第 `col` 列的元素地址为：

```text
storage[offset + row * stride[0] + col * stride[1]]
```

连续行优先矩阵的步长是 `[cols,1]`，地址可以简化为 `offset + row * cols + col`。CPU 内核正是按这个公式读取元素，因此转置或跨步切片要先整理成连续副本。

每个输出元素由左输入的一行和右输入的一列计算。`try_compute(lhs, rhs, &output)` 先检查矩阵对象和形状，再把三个缓冲区指针与 `M、K、N` 写入 `MatmulRequest`；`compute()` 使用同一流程，在失败时抛出异常。

`MatmulRequest` 本身不保存步长、缓冲区容量或设备类型。连续行优先、Float32、空间足够和三个缓冲区互不重叠属于调用约定；CPU 与 CUDA 计算后端分别解释指针所在的内存位置。

## 从张量视图到输出写回

<a href="https://github.com/datawhalechina/cpp-llm-engine/blob/main/code/chapter03_matmul/src/tensor_matmul_adapter.cpp"><code>tensor_matmul_adapter.cpp</code></a> 按下面的顺序处理 Chapter02 视图：

| 步骤 | 代码检查或操作 | 目的 |
| --- | --- | --- |
| 1 | 检查存储范围、二维形状、Float32 和 CPU 设备 | 确认地址和元素解释有效 |
| 2 | 检查连续行优先步长 | 让内核可以使用 `row * cols + col` 寻址 |
| 3 | 基址加 offset，创建 `MatmulRequest` | 指向视图中的第一个参与计算元素 |
| 4 | 在临时连续结果中运行 CPU 计算后端 | 失败时保留调用者原来的输出 |
| 5 | 计算成功后复制到 `MutableTensorViewRef` | 一次提交完整结果 |

切片或转置产生的非连续视图会返回 `matmul requires contiguous row-major input`。调用 `contiguous()` 得到连续副本后，可以重新提交计算。

## 失败时为什么保留原输出

`MatMulOp` 先创建临时 `Matrix`，视图适配器先创建临时连续缓冲区。只有计算后端返回成功，结果才会写入调用者提供的输出。形状、地址或执行阶段失败时，调用者仍能读取提交前的完整数据。

这段临时结果属于一次同步调用。后续 CUDA 和量化实现还会复用更大的工作区；工作区的容量、CUDA 流和复用时机分别在 [Chapter02 内存布局与复用](../chapter02_tensor_ops/04_memory_layout_and_reuse.md) 和 <a href="https://github.com/datawhalechina/cpp-llm-engine/blob/main/code/cuda/README.md">CUDA 代码设计</a>中展开。

## 动手验证

```bash
bash code/chapter03_matmul/scripts/run.sh
```

测试覆盖合法矩阵、非零偏移视图、显式连续化，以及空引用、错误类型、越界、非连续布局和形状不匹配。所有输入检查通过后，再进入 [`03.3`](./03_cpu_reference.md) 阅读实际计算循环和独立复算方法。
