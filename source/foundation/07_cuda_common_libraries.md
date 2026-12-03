# F07 CUDA 常用库

CUDA 库按问题选择，不按名气堆叠。Foundation 先建立问题与工具的映射，具体计算核位于 `code/cuda`，算子接口、调度和性能证据分别由 Chapter03–05、08、09 展开。

## 工具链与计算库有什么区别

| 对象 | 负责什么 | 怎样进入程序 |
| --- | --- | --- |
| `nvcc` | 协调 CUDA 源码编译 | 构建时调用，见 [F03](./03_cuda_environment_basics.md) |
| CUDA Runtime | 设备内存、计算核启动、复制、流与事件 | 包含 `cuda_runtime.h`，链接运行时库 |
| cuBLAS | GPU 向量与矩阵运算 | 包含 `cublas_v2.h`，链接 cuBLAS，再调用库函数 |
| CMake | 查找工具链与库，组织依赖 | 配置阶段生成构建规则，见 [F02](./02_cmake_build_basics.md) |

头文件提供声明，链接库提供实现，运行时环境提供设备与所需动态库。因此“找到头文件”“链接成功”“设备上结果正确”需要分别检查。

## 计算问题与 CUDA 库

| 问题 | 常见工具 | 教程中的位置 |
| --- | --- | --- |
| 稠密矩阵乘法 | cuBLAS | Chapter03 后端 |
| 计算核模板和分块 | CUTLASS | Chapter03/05 扩展阅读 |
| 设备端容器和排序 | Thrust、CUB | 算子或辅助路径 |
| 重复启动开销 | CUDA Graph | Chapter08 |
| 多 GPU 通信 | NCCL | 服务扩展，不是 CPU 主线 |
| 深度学习算子集合 | cuDNN | 外部框架对照 |

## 选择顺序

```text
CPU 参考实现
  -> CUDA 计算核 / cuBLAS
  -> 正确性对照
  -> 性能基准
  -> 再考虑 Graph、异步拷贝或通信
```

异步拷贝和 CUDA Graph 是建立同步基线后的优化手段。单 GPU 主线先完成设备执行与正确性对照，再把 NCCL 留给多 GPU 扩展。

## 从第一个程序到库调用

先用 [F03 的完整程序](./03_cuda_environment_basics.md#最小示例) 验证编译、启动和数据复制，再用 FQ10 建立向量计算的 CPU/CUDA 对照。随后进入 [03.5 cuBLAS 后端](../chapter03_matmul/05_cublas_implement.md)，学习句柄创建、指定 CUDA 流、调用 SGEMM、同步与释放。

F03 的程序自写计算核；03.5 则把矩阵乘交给 cuBLAS 提供的实现。表中的 CUTLASS、CUB、NCCL 等按相应问题选读，具体已实现能力以章节正文和代码入口为准。

## 验证与练习

验证顺序是：解释库解决的问题、指出它位于算子还是运行时、用 CPU 结果对照 GPU 结果。对应练习见 [Foundation 正文与练习映射](./exercise_map.md)，完成 FQ10；继续实践时进入 `code/cuda` 的设备内存、CUDA 流、计算核和 cuBLAS 测试。
