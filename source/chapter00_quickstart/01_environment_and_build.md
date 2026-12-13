# 00.1 准备环境并构建 llama.cpp

本节在 Linux/WSL2 中准备工具并构建 llama.cpp。以下命令均从仓库根目录执行。

## 运行环境

| 项目 | 要求 |
| --- | --- |
| 系统 | Linux；Windows 使用 WSL2 Ubuntu |
| 编译器 | 支持 C++17，建议 GCC 11+ 或 Clang 14+ |
| 构建工具 | CMake 3.20+、Git、Bash、curl |
| TinyLlama 运行资源 | 至少 3 GiB 可用磁盘，建议 4 GiB 可用内存 |

Windows 用户先在管理员 PowerShell 中安装 WSL2：

```powershell
wsl --install -d Ubuntu-22.04
```

在 Ubuntu 终端安装工具。WSL2 用户建议将仓库放在 `~/` 下：

```bash
sudo apt update
sudo apt install -y build-essential cmake git curl
```

检查版本，运行最小程序：

```bash
cmake --version
g++ --version || clang++ --version
git --version
bash code/chapter00_quickstart/run.sh
```

`100% tests passed` 表示最小程序与脚本测试通过，编译器、CMake 和脚本入口可用。

## 构建 llama.cpp

本章固定以下提交，使运行参数和输出格式一致：

```bash
LLAMA_CPP_COMMIT=fcc891545b0f06de346d8f67d1e6c61f9bf0e777
test -d llama.cpp/.git || git clone https://github.com/ggml-org/llama.cpp.git llama.cpp
git -C llama.cpp checkout "$LLAMA_CPP_COMMIT"
cmake -S llama.cpp -B llama.cpp/build-cpu \
  -DCMAKE_BUILD_TYPE=Release \
  -DGGML_CUDA=OFF
cmake --build llama.cpp/build-cpu -j"$(nproc)"
test -x llama.cpp/build-cpu/bin/llama-simple
```

产物 `llama-simple` 用于加载模型、分词和生成。

## 可选 CUDA 构建

配置好 [CUDA 环境](../guides/setup_cuda.md)后，使用 CMake 3.24+ 和独立构建目录保留 CPU/CUDA 两套产物：

```bash
cmake -S llama.cpp -B llama.cpp/build-cuda \
  -DCMAKE_BUILD_TYPE=Release \
  -DGGML_CUDA=ON
cmake --build llama.cpp/build-cuda -j"$(nproc)"
```
