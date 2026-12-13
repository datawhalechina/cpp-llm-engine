# 00.1 Prepare the Environment and Build llama.cpp

Prepare the tools and build llama.cpp on Linux or WSL2. Run the commands below from the root of your cpp-llm-engine checkout, except for the Windows installation command.

## Requirements

| Item | Requirement |
| --- | --- |
| Operating system | Linux; on Windows, use WSL2 Ubuntu |
| Compiler | C++17 support; GCC 11+ or Clang 14+ is recommended |
| Build tools | CMake 3.20+, Git, Bash, and curl |
| TinyLlama resources | At least 3 GiB of free disk space; 4 GiB of available RAM is recommended |

On Windows, install WSL2 from an administrator PowerShell terminal:

```powershell
wsl --install -d Ubuntu-22.04
```

Install the tools in an Ubuntu terminal. For WSL2, keep the repository in the Linux filesystem, such as under `~/`:

```bash
sudo apt update
sudo apt install -y build-essential cmake git curl
```

Check the tool versions and run the minimal program:

```bash
cmake --version
g++ --version || clang++ --version
git --version
bash code/chapter00_quickstart/run.sh
```

`100% tests passed` confirms that the minimal program and script tests passed, and that the compiler, CMake, and script entry point work together.

## Build llama.cpp

Use the pinned revision below so that command-line options and output formats match the tutorial:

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

The resulting `llama-simple` executable loads the model, tokenizes text, and generates output.

## Optional CUDA Build

After preparing the [CUDA environment (Chinese)](/guides/setup_cuda), use CMake 3.24+ and a separate build directory to keep both CPU and CUDA executables:

```bash
cmake -S llama.cpp -B llama.cpp/build-cuda \
  -DCMAKE_BUILD_TYPE=Release \
  -DGGML_CUDA=ON
cmake --build llama.cpp/build-cuda -j"$(nproc)"
```
