# 00.2 Choose and Prepare a Real Model

The default model, TinyLlama 1.1B Chat Q4_K_M, is about 638 MiB. It retains 22 decoder blocks and a real tokenizer, making it practical to study layer by layer on CPU. Later chapters use the same GGUF file for the loader, decoder, and generation runtime, and compare their results with llama.cpp.

GGUF stores model configuration, vocabulary, and weights in one file. `Q4_K_M` in the filename identifies the weight quantization variant; Chapter05 explains the quantization methods.

## Models and Learning Goals

The four models share a text-generation pipeline while introducing different structures that the engine must handle. Start with TinyLlama, then download another model when studying its architectural differences.

![Shared inference pipeline and the architectural differences of four models](../../../source/assets/diagrams/en/chapter00-model-choices.svg)

| Model | What it helps you study |
| --- | --- |
| TinyLlama 1.1B Chat | The complete path from model loading and quantized Linear to generation and serving |
| Qwen3-0.6B | A second dense architecture, Q/K normalization, and the NeoX rotary-position layout |
| Qwen1.5-MoE-A2.7B-Chat | Routing, expert selection, shared experts, and expert-grouped execution |
| DeepSeek-V2-Lite | Multi-head latent attention (MLA), compressed K/V, and mixed dense/MoE layers |

A mixture-of-experts (MoE) model executes only a subset of its experts for each token. Total parameters affect weight storage, while active parameters affect computation per token. Check the resource requirements in [model support (Chinese)](/reference/model_support) before downloading a larger model.

## Download TinyLlama

Run from the repository root:

```bash
mkdir -p llama.cpp/models
curl -L --fail --retry 3 -C - \
  -o llama.cpp/models/tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf \
  https://huggingface.co/TheBloke/TinyLlama-1.1B-Chat-v1.0-GGUF/resolve/main/tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf
```

If the download is interrupted, repeat the same command to resume it. Verify the completed file:

```bash
echo '9fecc3b3cd76bba89d504f29b616eedf7da85b96540e490ca5824d3f7d2776a0  llama.cpp/models/tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf' \
  | sha256sum --check
```

`OK` means that the file matches the expected checksum.

## Other Models

Choose a download command for the topic you want to study. These scripts support resuming downloads and check the file size and SHA256:

```bash
bash code/chapter00_quickstart/download_qwen3.sh
bash code/chapter00_quickstart/download_qwen15_moe.sh
bash code/chapter00_quickstart/download_deepseek_v2_lite.sh
```

Run commands for these models are listed in the [code README (Chinese)](https://github.com/datawhalechina/cpp-llm-engine/blob/main/code/chapter00_quickstart/README.md#运行与验证).
