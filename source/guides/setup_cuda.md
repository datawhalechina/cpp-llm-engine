# CUDA 安装与配置

本指南配置仓库的 NVIDIA 单卡 CUDA 环境。CUDA 模块要求 CMake 3.24+ 和支持 C++17 的编译器；已有设备结果使用 Ubuntu、GCC 13 与 CUDA 12.8。

## 准备环境

- **Linux**：按 [NVIDIA 安装指南](https://docs.nvidia.com/cuda/archive/12.8.0/cuda-installation-guide-linux/index.html)选择与 GPU、发行版和宿主编译器兼容的驱动与 CUDA 工具包（Toolkit）。
- **Windows**：使用 WSL2 Ubuntu，按 [NVIDIA WSL 指南](https://docs.nvidia.com/cuda/archive/12.8.0/wsl-user-guide/index.html)在 Windows 安装驱动，在 WSL 内安装 Toolkit、CMake 和编译器；不要在 WSL 内安装 Linux 显卡驱动。

基础工具准备见 [Chapter00](../chapter00_quickstart/01_environment_and_build.md)，驱动、编译器与运行时的分工见 [F03 CUDA 基础](../foundation/03_cuda_environment_basics.md)。

## 选择版本

在 Linux/WSL 终端中选择 Toolkit 路径；下例使用 CUDA 12.8，按实际安装位置修改：

```bash
export CUDA_HOME=/usr/local/cuda-12.8
export PATH="$CUDA_HOME/bin:$PATH"
export LD_LIBRARY_PATH="$CUDA_HOME/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
hash -r
```

检查设备与工具版本：

```bash
nvidia-smi
nvcc --version
cmake --version
c++ --version
```

`CUDA_HOME` 指向含 `bin/nvcc` 的 Toolkit 根目录。`nvidia-smi` 显示的是驱动支持的 CUDA 版本，`nvcc --version` 显示所选工具包版本；构建时核对 CMake 输出使用了同一套 Toolkit。

## 设备验收

从仓库根目录运行组件测试：

```bash
bash code/cuda/scripts/run.sh
```

CTest 全部通过，说明所选工具链能在真实 GPU 上执行仓库组件。随后按 [GPU 学习计划](./gpu_learning_plan.md)进入真实模型、生成和服务；完整命令见 [CUDA 代码说明](https://github.com/datawhalechina/cpp-llm-engine/blob/main/code/cuda/README.md)与[引擎代码说明](https://github.com/datawhalechina/cpp-llm-engine/blob/main/code/engine/README.md)。

## 常见故障

| 现象 | 优先检查 |
| --- | --- |
| `nvidia-smi` 找不到设备 | 宿主机驱动、容器或 WSL 的 GPU 访问 |
| `nvcc` 不存在或 CMake 选错版本 | `$CUDA_HOME/bin/nvcc`、`PATH` 与 CMake 配置输出 |
| 编译通过，设备执行失败 | 第一条失败的 CTest、目标 GPU 架构与驱动兼容性 |
| CPU/CUDA 数值对照失败 | 形状、类型、请求位置、K/V 与参考结果 |
| 显存不足 | 模型权重、上下文长度和并发请求数 |
