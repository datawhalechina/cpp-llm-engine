# F03 CUDA 与环境基础

CUDA 程序把主机上的控制逻辑与 GPU 上的计算核（kernel）连接起来。驱动、工具链和运行时分别负责设备访问、代码生成和执行支持。

## 驱动、工具链与设备

| 组成 | 作用 | 常见检查方式 |
| --- | --- | --- |
| 驱动（Driver） | 操作系统访问 GPU | `nvidia-smi` 与设备权限 |
| 工具包（Toolkit） | 提供 `nvcc`、头文件和开发库 | 编译器版本与安装路径 |
| CUDA 运行时（CUDA Runtime） | 提供设备枚举、内存和执行 API | 设备枚举与最小程序 |
| 构建目标 | 声明 CUDA 源文件、目标架构和链接库 | CMake 配置与编译日志 |

## CPU 与 CUDA 的分工

`nvcc` 是 CUDA 编译驱动程序，负责协调主机代码与设备代码的编译；它不是计算库。主机代码交给兼容的 C++ 编译器处理，设备代码交给 CUDA 工具链生成 GPU 代码，最后一起进入程序。`.cpp` 通常用于主机 C++，含设备函数或计算核启动的文件通常使用 `.cu`。

```text
CMake / 构建工具 → nvcc → 主机代码 → 宿主 C++ 编译器
                       └→ 设备代码 → GPU 目标代码
                              ↓
                    链接 CUDA Runtime 等库 → 程序
```

宿主编译器需要符合所选 Toolkit 的支持范围。`nvcc -ccbin /path/to/g++` 可指定宿主编译器；CMake 首次配置可用 `CMAKE_CUDA_HOST_COMPILER` 指定。CPU 和 CUDA 工具链的选择分别记录，具体版本检查见 [CUDA 环境指南](../guides/setup_cuda.md)。

CPU 代码通常负责准备输入、分配资源和提交任务，GPU 计算核负责设备上的并行计算。主机与设备内存分开管理，数据复制和完成通知因此成为程序的一部分。

## 最小示例

在下面的 `cuda_probe.cu` 中，一个 GPU 线程写入 `42`，主机复制结果并与预期值比较：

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

编译通过说明工具链可用；运行输出 `42` 才同时检查了设备分配、计算核执行、同步、下载和释放。`cudaGetLastError()` 检查启动错误，随后同步以观察设备执行错误。示例中的主机变量 `answer` 只有在复制完成后才包含设备结果。

## 选择目标 GPU 架构

GPU 目标架构决定生成哪类设备指令，独立于主机端的 C++17 语言标准。`-arch=native` 按构建时可见的 GPU 生成代码，适合在本机编译并运行；CMake 的 `CUDA_ARCHITECTURES=native` 从 3.24 起可用，仓库 CUDA 模块也要求 CMake 3.24+。

在 GPU 不可见的容器、沙箱或构建机中，可按部署设备显式指定目标架构。例如 `nvcc -arch=sm_80` 或 CMake 的 `-DCMAKE_CUDA_ARCHITECTURES=80` 对应计算能力 8.0；数字应按目标 GPU 和 Toolkit 支持范围选择，并非所有机器都填 `80`。

目标架构在构建时写入产物。之后改变 GPU 可见性不会自动改变已有设备代码；重新构建并检查实际编译参数，才能确认产物针对哪种设备生成。
