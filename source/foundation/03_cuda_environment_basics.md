# F03 CUDA 与环境基础

CUDA 学习先解决“环境是否可用”和“CPU 结果如何作为基线”，再进入计算核（kernel）、cuBLAS 和异步执行。CPU 主线可以独立完成，GPU 路线在此基础上增加设备执行。

## 驱动、工具链与设备

| 检查对象 | 需要确认什么 | 失败时先看哪里 |
| --- | --- | --- |
| 驱动（Driver） | 系统能发现 GPU | `nvidia-smi` 或设备权限 |
| 工具包（Toolkit） | `nvcc` 和头文件可用 | CUDA 安装与 `PATH` |
| CUDA 运行时（CUDA Runtime） | 程序能枚举设备 | 动态库和运行时版本 |
| 构建开关 | 构建目标确实编译 CUDA 文件 | CMake 配置和日志 |
| CPU 路径 | CPU 正确性测试通过 | CPU 参考实现 |

## CPU 与 CUDA 的分工

`nvcc` 是 CUDA 编译驱动程序，负责协调主机代码与设备代码的编译；它不是计算库。主机代码交给兼容的 C++ 编译器处理，设备代码交给 CUDA 工具链生成 GPU 代码，最后一起进入程序。`.cpp` 通常用于主机 C++，含设备函数或计算核启动的文件通常使用 `.cu`。

```text
CMake / 构建工具 → nvcc → 主机代码 → 宿主 C++ 编译器
                       └→ 设备代码 → GPU 目标代码
                              ↓
                    链接 CUDA Runtime 等库 → 程序
```

宿主编译器需要符合所选 Toolkit 的支持范围。`nvcc -ccbin /path/to/g++` 可指定宿主编译器；CMake 首次配置可用 `CMAKE_CUDA_HOST_COMPILER` 指定。CPU 和 CUDA 工具链的选择分别记录，具体版本检查见 [CUDA 环境指南](../guides/setup_cuda.md)。

| 路径 | 负责什么 | 本教程入口 |
| --- | --- | --- |
| CPU | 正确性、调试、回归和基线性能 | 默认路径，贯穿 Chapter 01-10 |
| CUDA | 设备内存、计算核和加速对照 | FQ10、Chapter03 以后 |
| 外部框架 | 展示生产实现的选择 | llama.cpp、vLLM、TensorRT-LLM |

`GGML_CUDA=ON` 是 llama.cpp 的构建选项；教程自己的代码使用类似 `ENABLE_CUDA` 的构建目标选项。学习重点是构建开关如何改变代码路径，而不是记住某个项目的变量名。

## 最小示例

下面是独立的编译与执行检查，把它命名为 `cuda_probe.cu`。一个 GPU 线程写入 `42`，主机复制结果并与预期值比较：

```cpp
#include <cuda_runtime.h>
#include <iostream>

__global__ void write_answer(int* output) { *output = 42; }

int main() {
    int* device = nullptr;
    int answer = 0;
    cudaError_t status = cudaMalloc(reinterpret_cast<void**>(&device), sizeof(int));
    if (status == cudaSuccess) {
        write_answer<<<1, 1>>>(device);
        status = cudaGetLastError();
    }
    if (status == cudaSuccess) status = cudaDeviceSynchronize();
    if (status == cudaSuccess) {
        status = cudaMemcpy(&answer, device, sizeof(int), cudaMemcpyDeviceToHost);
    }
    if (device != nullptr) {
        const auto released = cudaFree(device);
        if (status == cudaSuccess) status = released;
    }
    if (status != cudaSuccess) {
        std::cerr << cudaGetErrorString(status) << '\n';
        return 1;
    }
    std::cout << answer << '\n';
    return answer == 42 ? 0 : 1;
}
```

在 GPU 可见的终端中运行：

```bash
nvcc --version
nvcc -std=c++17 -arch=native cuda_probe.cu -o cuda_probe
./cuda_probe
```

编译通过说明工具链可用；运行输出 `42` 才同时检查了设备分配、计算核执行、同步、下载和释放。`cudaGetLastError()` 检查启动错误，随后同步以观察设备执行错误；向量边界和更多输入形状继续在 FQ10 中练习。

## 选择目标 GPU 架构

GPU 目标架构决定生成哪类设备指令，独立于主机端的 C++17 语言标准。`-arch=native` 按构建时可见的 GPU 生成代码，适合在本机编译并运行；CMake 的 `CUDA_ARCHITECTURES=native` 从 3.24 起可用，仓库 CUDA 模块也要求 CMake 3.24+。

在 GPU 不可见的容器、沙箱或构建机中，可按部署设备显式指定目标架构。例如 `nvcc -arch=sm_80` 或 CMake 的 `-DCMAKE_CUDA_ARCHITECTURES=80` 对应计算能力 8.0；数字应按目标 GPU 和 Toolkit 支持范围选择，并非所有机器都填 `80`。

使用 CUDA 12.8 时，`nvcc -arch=native` 在看不到受支持 GPU 时可能警告后回退到默认架构。之后仅让设备可见不会自动重编已有目标文件：应重新构建相关 CUDA 目标，并检查详细构建日志，再采集性能。行为与参数见 [NVCC 12.8 编译器手册](https://docs.nvidia.com/cuda/archive/12.8.0/cuda-compiler-driver-nvcc/index.html)。

## 验证与练习

验证顺序：确认设备 -> 配置 CUDA 构建目标 -> 编译 -> 枚举设备 -> 与 CPU 结果比较。对应练习见 [Foundation 正文与练习映射](./exercise_map.md)，完成 `FQ10`；它验证计算核映射，环境问题仍按本节表格排查。

仓库的第一条自研 CUDA 路径从 <a href="https://github.com/datawhalechina/cpp-llm-engine/blob/main/code/cuda/include/cpp_llm_engine/cuda/device_buffer.h"><code>DeviceBuffer</code></a> 开始。它独立于 CPU 默认回归，测试错误传播、设备与页锁定主机内存、流、事件和异步复制。使用兼容 Toolkit 的宿主环境运行：

```bash
CUDA_HOME=/usr/local/cuda-12.8 bash code/cuda/scripts/run.sh
```

| 代码对象 | 学习重点 | 验证证据 |
| --- | --- | --- |
| `CudaStatus` | 保留 CUDA 错误码、操作名和可读信息 | 人工错误和启动错误能转成核心 `Status` |
| `DeviceBuffer` | move-only 所有权、零长度和显式释放 | `cudaMalloc/cudaFree` 与移动后源对象变空 |
| `PinnedHostBuffer` | 页锁定主机内存和可重叠复制前提 | `cudaMallocHost/cudaFreeHost`、移动和重复释放 |
| `CudaStream` / `CudaEvent` | 异步顺序、同步边界和 GPU 经过时间 | 同一 CUDA 流串联 H2D、计算核、D2H，并由事件记录完成时间 |
| 同步/异步 H2D/D2H | 主机指针、偏移、容量和 CUDA 流边界 | 真实计算核前后数据正确，无效句柄和越界在入队前拒绝 |
| `CudaElementwiseBackend` | 网格/线程块、非整除边界和后端设备身份 | 向量加法与 CPU 基准结果一致，固定负载用事件多轮计时 |
