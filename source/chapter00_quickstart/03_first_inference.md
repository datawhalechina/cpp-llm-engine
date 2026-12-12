# 00.3 运行第一次推理与排错

输入文本先由分词器转换为词元编号，模型根据已有序列计算下一词元的候选分数（logits），采样器选择一个词元，再把它加入序列继续生成。贪心采样每次选择分数最高的候选。

![真实文本生成的数据链，以及 Chapter01、04、05、06 对应的实现阶段](../assets/diagrams/chapter00-real-inference-chain.svg)

## 运行 CPU 基线

从仓库根目录执行：

```bash
bash code/chapter00_quickstart/run_real_inference.sh
```

脚本读取 TinyLlama GGUF，使用 `llama.cpp/build-cpu/bin/llama-simple` 处理 `Hello, world`，最多生成 8 个新词元，并显示生成文本和耗时。

更换输入文本和生成长度：

```bash
bash code/chapter00_quickstart/run_real_inference.sh "Hello TinyLlama" 4
```

## 怎样理解输出

| 输出 | 含义 |
| --- | --- |
| `model:` | 实际读取的 GGUF 路径 |
| 生成文本 | 生成词元经分词器解码后的文字 |
| `decoded_tokens=N` | 实际生成数量，成功运行时大于 0 |
| `prompt eval` / `eval` | 输入处理和后续解码的耗时或速度 |

`real inference passed` 表示模型成功生成了词元。比较结果时，保持模型文件、源码版本、输入文本和采样方式一致。

## 可选 GPU 运行

完成 [00.1 的 CUDA 构建](./01_environment_and_build.md#可选-cuda-构建)后，指定 CUDA 产物目录和交给 GPU 的模型层数：

```bash
LLAMA_CPP_BUILD_DIR="$PWD/llama.cpp/build-cuda" \
CHAPTER00_GPU_LAYERS=99 \
bash code/chapter00_quickstart/run_real_inference.sh "Hello TinyLlama" 4
```

`99` 超过 TinyLlama 的层数，表示尽量把所有层放到 GPU；设为 `0` 则由 CPU 执行。显存除权重外，还需保存历史词元的键/值（K/V）和计算临时数据。显存不足时降低该值，让部分层留在 CPU。

## 排查问题

| 现象 | 检查与处理 |
| --- | --- |
| `run.sh` 编译失败 | 检查 C++17 编译器、CMake 版本和报错行 |
| `llama.cpp` 存在但没有 `.git` | 将误建目录改名后重新克隆 |
| 找不到 `llama-simple` | 完成 00.1 的构建，或用 `LLAMA_CPP_BUILD_DIR` 指定已有产物目录 |
| 找不到 GGUF | 完成 00.2 的下载，或用 `CPP_LLM_ENGINE_MODEL_PATH` 指定模型 |
| SHA256 不一致 | 检查续传是否完整；损坏文件需重新下载 |
| 模型执行失败 | 在运行命令前加 `CHAPTER00_VERBOSE=1` 查看完整日志 |
| CUDA 配置或执行失败 | 检查驱动、Toolkit 和设备可见性；CPU 产物保留在 `build-cpu` |
| 显存不足 | 降低 `CHAPTER00_GPU_LAYERS`，让部分层留在 CPU |
