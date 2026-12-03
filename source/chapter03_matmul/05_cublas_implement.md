# 03.5 选读：接入 cuBLAS 计算后端

CPU 内核按行优先读取矩阵，cuBLAS 默认按列优先解释内存。本节跟踪 `CublasMatmulBackend` 怎样交换输入矩阵和维度参数，通过复用原设备内存得到相同输出。实现和测试分别位于 <a href="https://github.com/datawhalechina/cpp-llm-engine/blob/main/code/cuda/src/cublas_matmul_backend.cpp"><code>cublas_matmul_backend.cpp</code></a> 与 <a href="https://github.com/datawhalechina/cpp-llm-engine/blob/main/code/cuda/tests/cuda_cublas_matmul_test.cu"><code>cuda_cublas_matmul_test.cu</code></a>。

## 先看一次库调用怎样完成

cuBLAS 是计算库，`nvcc` 是 CUDA 编译工具，CUDA 流负责排列设备操作。一次矩阵乘法沿下面的顺序推进：

```text
创建 CUDA 流与 cuBLAS 句柄
  → 分配设备输入输出，上传矩阵
  → cublasSetStream 把本次调用绑定到流
  → cublasSgemm 提交矩阵乘法
  → 在同一流下载结果并同步
  → 与 CPU 参考值比较
  → 释放设备内存、句柄与流
```

`cublasCreate` 创建持有库状态的 `cublasHandle_t`，它通常跨多次运算复用。计算调用返回的状态说明本次库调用是否成功；设备工作还可能在异步执行，结果验证前需要完成相应同步。仓库用 `CublasMatmulBackend`、`CudaStream` 和设备缓冲对象管理这些资源及失败路径。

### CMake 怎样连接 cuBLAS

仓库的 `code/cuda/CMakeLists.txt` 启用 `CXX` 与 `CUDA` 语言，再查找 Toolkit 并声明链接目标。核心配置如下，省略的是已有源码列表：

```cmake
project(cpp_llm_engine_cuda LANGUAGES CXX CUDA)
find_package(CUDAToolkit REQUIRED)
# cpp_llm_engine_cuda target 已由 add_library 和源码列表创建。
target_link_libraries(cpp_llm_engine_cuda
    PUBLIC cpp_llm_engine_core CUDA::cudart CUDA::cublas)
```

`CUDA::cudart` 和 `CUDA::cublas` 是 CMake 导入目标，携带库位置和使用要求；它们不是 C++ 命名空间。包含 `cublas_v2.h` 让编译器知道接口，链接 `CUDA::cublas` 才连接具体实现。详见 [CMake 的 FindCUDAToolkit 文档](https://cmake.org/cmake/help/latest/module/FindCUDAToolkit.html)。

## 行优先布局映射

需要计算的矩阵乘法是：

```text
C[M,N] = A[M,K] * B[K,N]
```

cuBLAS 默认按列优先布局解释内存。当前实现交换传入的 A/B 参数：`B[K,N]` 的行优先内存被解释为列优先 `B^T[N,K]`，`A[M,K]` 同理被解释为 `A^T[K,M]`。因此 cuBLAS 实际计算：

```text
C^T[N,M] = B^T[N,K] * A^T[K,M]
```

| SGEMM 参数 | 当前值 | 原因 |
| --- | --- | --- |
| 第一个矩阵 | `request.rhs` | 作为 `B^T[N,K]` 解释 |
| 第二个矩阵 | `request.lhs` | 作为 `A^T[K,M]` 解释 |
| `transa/transb` | `CUBLAS_OP_N / CUBLAS_OP_N` | 内存视角已经完成转置解释 |
| `m/n/k` | `N / M / K` | 输出按 `C^T[N,M]` 计算 |
| `lda/ldb/ldc` | `N / K / N` | 对应三个列优先矩阵的行数 |

`SGEMM` 表示单精度通用矩阵乘法，完整运算为 `C = alpha * op(A) * op(B) + beta * C`。本章固定 `alpha=1`、`beta=0`，生成新的乘积结果；这里的 A/B 是矩阵名称，性能实验中的 A/B 则表示基线与候选实现。

## CUDA 流、句柄与错误状态

`CublasMatmulBackend` 持有一个可以移动的 `cublasHandle_t`。每次 `compute()` 接收 `CudaStream` 并调用 `cublasSetStream`，本次 SGEMM 因而进入指定 CUDA 流。

`CublasStatus` 保留原始 `cublasStatus_t`、操作名和可读错误，并能转换为核心层的 `Status`。计算后端在调用库函数前拒绝空句柄、无效 CUDA 流、空指针、零维和超出 cuBLAS `int` 范围的维度。

## 运行 GPU 对照

从仓库根目录运行：

```bash
CUDA_HOME=/usr/local/cuda-12.8 bash code/cuda/scripts/run.sh
```

测试用 `1x1x1`、`2x3x4`、`7x5x9` 和 `31x33x17` 与 CPU 三重循环逐元素对照。固定 `256x256x256` 负载经过 1 次预热后使用 CUDA 事件记录 10 轮 SGEMM；设备到主机的数据复制和结果检查位于计时区间之外。

多形状逐元素对照属于正确性证据。固定负载计时只确认 CUDA 事件和计时区间能够工作，不用于判断 CPU、cuBLAS 或自定义计算内核谁更快。正式性能结论需要使用 [`Chapter09`](../chapter09_performance/next/intro.md) 的固定环境、重复采样和配对 A/B。
