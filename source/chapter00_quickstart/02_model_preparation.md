# 00.2 选择并准备真实模型

默认模型 TinyLlama 1.1B Chat Q4_K_M 约 638 MiB，保留 22 层解码器和真实分词器，适合在 CPU 上逐层学习。后续加载器、解码器和生成运行时都使用同一份 GGUF，与 llama.cpp 对照结果。

GGUF 将模型配置、词表与权重保存在同一文件中；文件名中的 `Q4_K_M` 标记权重量化版本，量化原理在 Chapter05 展开。

## 模型与学习主题

四个模型共享文本生成主干，并逐步增加需要适配的结构。首轮准备 TinyLlama，学习模型差异时再下载其他模型。

![四个模型的共同推理主干与架构分叉](../assets/diagrams/chapter00-model-choices.svg)

| 模型 | 适合学习什么 |
| --- | --- |
| TinyLlama 1.1B Chat | 从模型加载、量化线性层到生成服务的完整主线 |
| Qwen3-0.6B | 第二种稠密架构、Q/K 归一化与 NeoX 位置旋转布局 |
| Qwen1.5-MoE-A2.7B-Chat | 路由器、专家选择、共享专家和按专家分组执行 |
| DeepSeek-V2-Lite | 多头潜在注意力（MLA）、压缩 K/V 与稠密/专家混合层 |

MoE（混合专家）模型每次只调用部分专家：总参数量影响权重占用，激活参数量影响每个词元的计算量。下载前可查[模型支持说明](../reference/model_support.md)中的资源要求。

## 下载 TinyLlama

从仓库根目录执行：

```bash
mkdir -p llama.cpp/models
curl -L --fail --retry 3 -C - \
  -o llama.cpp/models/tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf \
  https://huggingface.co/TheBloke/TinyLlama-1.1B-Chat-v1.0-GGUF/resolve/main/tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf
```

下载中断时重复同一命令续传。完成后校验文件内容：

```bash
echo '9fecc3b3cd76bba89d504f29b616eedf7da85b96540e490ca5824d3f7d2776a0  llama.cpp/models/tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf' \
  | sha256sum --check
```

输出 `OK` 表示文件通过校验。

## 其他模型

按学习主题选择一条下载命令；脚本支持续传，并校验文件大小和 SHA256：

```bash
bash code/chapter00_quickstart/download_qwen3.sh
bash code/chapter00_quickstart/download_qwen15_moe.sh
bash code/chapter00_quickstart/download_deepseek_v2_lite.sh
```

运行命令见[代码说明](https://github.com/datawhalechina/cpp-llm-engine/blob/main/code/chapter00_quickstart/README.md#运行与验证)。
