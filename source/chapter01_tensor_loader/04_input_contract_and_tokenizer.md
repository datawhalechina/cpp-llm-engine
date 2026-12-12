# 01.4 明确输入要求并接入分词器

一次文本推理需要两种输入：模型文件提供配置与权重，分词器把用户文本转换为模型词表中的词元编号（token ID）。

## 两条输入链怎样汇合

文本经分词器得到词元序列与输入长度；GGUF 经读取、适配和权重加载得到模型配置与张量。两条路径按词表大小对齐：每个词元编号都在 `[0, vocab_size)` 范围内，词嵌入和输出层（LM Head）的词表维度与它一致。

模型元数据还提供序列结束词元（EOS）等特殊词元编号，生成请求结合模型默认设置和请求参数确定停止条件。下图中的文本链提供词元序列，模型链提供配置与权重，两者交给解码器和生成运行时。

![文本与模型两条输入链在模型执行前汇合](../assets/diagrams/chapter01-input-contract.svg)

## 从教学 Tokenizer 到真实模型规则

教学接口位于 <a href="https://github.com/datawhalechina/cpp-llm-engine/blob/main/code/chapter01_tensor_loader/src/tokenizer.h"><code>tokenizer.h</code></a>：

```cpp
class Tokenizer {
public:
    TokenSequence encode(std::string_view text) const;
    std::string decode(const TokenSequence& tokens) const;
    std::size_t vocab_size() const;
};
```

教学 `Tokenizer` 用固定字母映射演示接口：字母转换为整数，未知字符转换为 `0`，解码时再还原已知字母。真实模型使用随模型提供的词表和分词规则，同一个整数在不同词表中可能代表不同文本。

`RealTokenizer` 通过 llama.cpp 的仅加载词表（vocab-only）接口读取 GGUF，再调用其分词 API 执行模型规则。教程负责接口适配，分词算法由 llama.cpp 提供，见 <a href="https://github.com/datawhalechina/cpp-llm-engine/blob/main/code/chapter01_tensor_loader/src/real_tokenizer.cpp"><code>real_tokenizer.cpp</code></a>。

分词器负责文本与词元编号之间的转换；聊天模板则先把系统、用户、助手等对话角色整理为模型约定的文本。本节验证使用原始提示文本；对话输入还需使用对应模型的聊天模板。

| 真实 Tokenizer 数据或规则 | 为什么影响结果 |
| --- | --- |
| 词表与词元编号 | 决定每个整数对应的字节序列 |
| 字节对编码（BPE）规则或 SentencePiece 分词模型 | 决定文本怎样切分与合并 |
| 规范化与 Unicode 处理 | 决定相同可见文本进入算法前的字节形式 |
| BOS（序列起始）、EOS（序列结束） | 标记序列边界，EOS 常用于停止生成 |
| PAD（填充）、UNK（未知词元） | 表示填充位置或无法映射的输入 |
| 对话模板 | 决定对话角色和生成提示怎样进入词元序列 |

## 进入解码器前检查什么

`ModelConfig` 位于 <a href="https://github.com/datawhalechina/cpp-llm-engine/blob/main/code/chapter01_tensor_loader/src/model_config.h"><code>model_config.h</code></a>，保存 `vocab_size`、`hidden_size`、`max_position`、`layer_count` 和 `max_new_tokens`。进入解码器前至少满足：

```text
ModelConfig.vocab_size == Tokenizer.vocab_size
0 <= token ID < vocab_size
embedding / lm_head 的词表维度 == vocab_size
prompt length + max new tokens <= max position
```

Chapter06 会把词元编号、长度上限和停止条件写入 `Request`；Chapter04 使用同一组词元编号查找嵌入向量并运行解码器。

## 验证

使用 Chapter00 准备的 llama.cpp 和 TinyLlama GGUF，运行真实分词器对照：

```bash
bash code/chapter01_tensor_loader/run_real_tokenizer.sh
```

`Hello TinyLlama` 应编码为 6 个词元，反分词后恢复原文。词元编号由这份模型的词表和分词规则决定。
