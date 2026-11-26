# 03.3 CPU 参考实现与正确性验证

CPU 参考实现按矩阵乘法公式直接写成三重循环，以清晰的索引、累加方向和输出位置提供数值基线。

## 三重循环怎样对应矩阵乘法

对于 `A[M,K] × B[K,N]`，输出元素 `C[i,j]` 沿 K 维累加：

```text
C[i,j] = sum(A[i,k] * B[k,j]), k = 0 ... K-1
```

外层 `i` 选择输出行，中层 `j` 选择输出列，内层 `k` 依次取出需要相乘的两个元素：

```cpp
for (std::size_t i = 0; i < M; ++i) {
    for (std::size_t j = 0; j < N; ++j) {
        float sum = 0.0f;
        for (std::size_t k = 0; k < K; ++k) {
            sum += A[i * K + k] * B[k * N + j];
        }
        C[i * N + j] = sum;
    }
}
```

循环结束时，`sum` 就是左矩阵第 `i` 行与右矩阵第 `j` 列的点积。这个写法直接暴露索引、累加维度和行优先地址，适合排查输入顺序、转置和形状错误。

## 请求怎样进入 CPU 内核

`MatMulOp::try_compute()` 将矩阵适配为 `MatmulRequest`；`try_compute_tensor_views_into()` 接收 Chapter02 的两个只读输入视图和一个可写输出视图；`CpuReferenceMatmulBackend` 负责分派；<a href="https://github.com/datawhalechina/cpp-llm-engine/blob/main/code/chapter03_matmul/src/cpu_kernel.cpp"><code>cpu_kernel.cpp</code></a> 校验指针和尺寸后执行循环。`try_compute_tensor_views()` 则返回一个新的教学 `Matrix`。

SIMD、分块和 GPU 可以换一种更快的计算方法，但输出仍要与这段循环比较。

## 用独立实现复算固定输入

默认 CTest 已经写入固定输入和期望结果。需要排查公式、CPU 索引或 cuBLAS 参数时，还可以用下面的 PyTorch 示例独立复算同一组矩阵：

```python
import torch

lhs = torch.tensor([[1, 2, 3], [4, 5, 6]], dtype=torch.float32)
rhs = torch.tensor([[7, 8], [9, 10], [11, 12]], dtype=torch.float32)
expected = torch.tensor([[58, 64], [139, 154]], dtype=torch.float32)

torch.testing.assert_close(lhs @ rhs, expected)
```

| 对照结果 | 优先检查 |
| --- | --- |
| PyTorch 正确，CPU 结果错误 | 三重循环索引、`M/N/K` 和行优先地址 |
| CPU 正确，cuBLAS 结果错误 | A/B 参数顺序、`m/n/k`、leading dimension 和设备指针 |
| 三者结果一致 | 当前形状的公式、CPU 索引和 CUDA 布局映射成立 |

这段代码是选做的独立复算示例，不属于仓库默认测试，也不是 CPU 主线的运行依赖。

## 运行并观察

运行 `bash code/chapter03_matmul/scripts/run.sh`。固定示例应得到 `value(0,0)=58` 和 `value(1,1)=154`；跨章测试还会检查非零偏移视图、切片连续化和转置连续化。接下来阅读 [`03.4`](./04_gemv_gemm.md)，把这套乘加关系放回 Decode 和 Prefill；完成 CPU 主线后，可以选读 [`03.5`](./05_cublas_implement.md)。
