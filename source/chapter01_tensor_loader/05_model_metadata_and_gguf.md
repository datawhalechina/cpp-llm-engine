# 01.5 模型元数据与 GGUF

GGUF 是本教程读取真实模型的文件格式，其中保存模型元数据、分词器配置、张量索引和权重数据。与教学格式 CIE1 的记录读取相比，本节还要解决两个问题：怎样从配置判断模型架构，以及怎样确认权重符合这套架构。

GGUF 数据区对齐、张量偏移和字节范围的统一计算见 [`F-LOAD-01`](../reference/formulas.md#f-load-01)。

模型元数据（metadata）声明隐藏维度、解码器块数量、注意力头数等配置。模型结构约束（schema）根据这些配置，检查所需权重是否存在、每个权重的形状是否正确。

例如，元数据声明隐藏维度为 `1024`；结构约束随后检查 `token_embd.weight` 的第一维是否为 `1024`，并检查每个解码器块是否具有该架构要求的注意力和 FFN 权重。

## GGUF 加载链

GGUF 读取器先提供键值与张量索引。配置适配器转换模型和分词器元数据，张量加载器按索引读取权重；两条路径在模型装配时汇合：

![GGUF 的配置与权重分支在稠密模型构建器汇合](../assets/diagrams/chapter01-gguf-loading-chain.svg)

分词器元数据来自同一份 GGUF。独立适配器读取词表、分数、词元类型、BOS/EOS 和可选聊天模板；张量加载器则按索引读取权重。

文件读取对应 <a href="https://github.com/datawhalechina/cpp-llm-engine/blob/main/code/chapter01_tensor_loader/src/gguf_reader.cpp"><code>GgufReader</code></a>，模型元数据转换对应 <a href="https://github.com/datawhalechina/cpp-llm-engine/blob/main/code/chapter01_tensor_loader/src/model_metadata_adapter.cpp"><code>ModelMetadataAdapter</code></a>，权重读取对应 <a href="https://github.com/datawhalechina/cpp-llm-engine/blob/main/code/chapter01_tensor_loader/src/gguf_tensor_loader.cpp"><code>GgufTensorLoader</code></a>。`ModelSchema` 检查模型结构；稠密模型再由 <a href="https://github.com/datawhalechina/cpp-llm-engine/blob/main/code/chapter01_tensor_loader/src/model_builder.cpp"><code>ModelBuilder</code></a> 装配。

## 配置、权重与模型布局

`ModelMetadata` 保存文件中转换得到的架构信息；`ModelConfig::from_metadata()` 从中提取词表、隐藏维度、层数、上下文长度等通用配置。注意力头、专家和 MLA 等字段保留在 `ModelMetadata` 中，供结构检查和对应模型使用。

以下字段属于 `ModelMetadata`：

| 字段 | 用途 |
| --- | --- |
| `architecture` | 选择对应模型结构约束 |
| `vocab_size` | 校验分词器、词嵌入和输出层 |
| `hidden_size` | 校验张量形状和解码器隐藏状态 |
| `max_position` | 限制输入长度和位置编号 |
| `layer_count` | 校验解码器块数量 |
| `attention_head_count` / `attention_head_count_kv` | 计算 Q 头和共享 K/V 头的投影宽度 |
| `attention_key_length` / `attention_value_length` | 确定 GQA 的头维度，或 MLA 每个词元保存的压缩 K/V 宽度 |
| `attention_key_length_mla` / `attention_value_length_mla` | 检查 MLA 展开后的 K/V 头宽度 |
| `expert_count` / `expert_used_count` | 检查专家总数与每个词元选择的专家数 |
| `bos_token_id` / `eos_token_id` | 标记输入输出中的特殊词元 |

TinyLlama 1.1B 提供本教程的第一条真实模型基线。`block_count=22` 对应 `blk.0` 到 `blk.21`；Llama 结构约束检查每个解码器块的九个权重张量，以及块堆栈之外的词嵌入、末尾归一化和输出权重。

Qwen3 复用同一批主体名称，但结构约束并不完全相同：

| 检查项 | Llama / TinyLlama | Qwen3 |
| --- | --- | --- |
| 注意力与 FFN 主体权重 | Q/K/V、输出投影、Gate/Up/Down | 复用相同主体名称 |
| 投影宽度 | Q 输出通常等于隐藏维度 | 按头数乘以头维度计算 |
| Q/K 归一化 | 没有独立权重 | 每层要求 `attn_q_norm.weight` 和 `attn_k_norm.weight` |
| 输出权重 | `output.weight` 必需 | 可以缺省并与 `token_embd.weight` 共享 |
| BOS | TinyLlama 文件提供 | 可以缺省，内部使用 `-1` 表示不存在 |

例如，Qwen3-0.6B 的隐藏维度是 1024，每个头的维度为 128。16 个查询头得到宽度 2048 的 Q 投影，8 个 K/V 头得到宽度 1024 的 K/V 投影；输出投影再将 2048 维注意力结果映射回 1024 维。加载器必须根据头数和头维度检查形状，直接将 Q 投影宽度设为隐藏维度会误判这个模型。

Qwen1.5-MoE 声明 24 层、60 个专家，每个词元选择 4 个专家。每层还要检查路由器、三组打包专家权重、共享专家门控和三组共享专家权重。`MoeDecoderTensorLayout` 保存这些权重的名称与形状。

DeepSeek-V2-Lite 同时改变注意力和 FFN 布局。多头潜在注意力（MLA）用低秩表示保存 K/V 历史；结构检查需要区分压缩缓存宽度与注意力投影使用的头宽度。

| DeepSeek2 字段 | 固定模型值 | 加载时的用途 |
| --- | --- | --- |
| K/V 低秩维度 | `512` | 每个词元保存的潜在 K/V 内容 |
| RoPE 维度 | `64` | 与 K/V 低秩内容共同形成 576 维压缩 K |
| MLA K/V 展开维度 | `192 / 128` | 检查注意力投影输出形状 |
| 前置稠密层数 | `1` | `blk.0` 使用普通 Gate/Up/Down FFN |
| 路由专家 | `64 选 6` | `blk.1` 以后检查 Router、专家和共享专家 |

DeepSeek2 GGUF 可以用通用 K/V 长度字段或 MLA 专用字段表示 `192 / 128`。元数据适配器把两种表示转换为相同的内部字段：576/512 的压缩缓存宽度和 192/128 的展开宽度。结构约束同时识别合并的 `attn_kv_b.weight` 和分离的 K-B、V-B 权重。

Llama/Qwen3 的 `ModelBuilder` 生成 `LoadedModel`：其中 `tensors` 持有权重数据，`DecoderInput` 保存名称映射。MoE/MLA 则使用各自的布局和分层权重加载器，将权重交给对应模型类。这样，执行模型时读取的是内部配置和权重对象，而不是 GGUF 键或文件偏移。

## 模型路径、架构与后端怎样选择

模型切换包含三个不同决定：

| 决定 | 信息来源 | 当前行为 |
| --- | --- | --- |
| 读取哪个模型 | 命令行模型路径或 `CPP_LLM_ENGINE_MODEL_PATH` | 调用者选择 GGUF 文件 |
| 使用哪种模型架构 | GGUF 的 `general.architecture` | Loader 自动识别 `llama`、`qwen3`、`qwen2moe` 或 `deepseek2`，并选择对应结构约束 |
| 在哪里执行 | CPU/CUDA 入口或设备配置 | 执行入口根据模型家族和可用后端创建对应执行器；支持范围见[模型支持表](../reference/model_support.md) |

## 检查真实文件

已下载 TinyLlama GGUF 时，构建检查工具并查看模型配置、张量索引与结构检查结果：

```bash
cmake -S code/chapter01_tensor_loader \
  -B /tmp/cpp-llm-engine-chapter01-build \
  -DCMAKE_BUILD_TYPE=Release
cmake --build /tmp/cpp-llm-engine-chapter01-build \
  --target gguf_inspect -j2
/tmp/cpp-llm-engine-chapter01-build/gguf_inspect \
  llama.cpp/models/tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf \
  --validate-schema
```

`schema: llama tensors valid` 表示权重名称与形状符合 Llama 结构，`decoder input: ready` 表示稠密模型对象已装配。模型的计算结果另由解码器测试检查。

更换模型路径可以检查其他 GGUF；`--tensor <名称>` 可查看单个权重的数据类型和形状。各模型脚本、固定输出及默认测试见[代码说明](https://github.com/datawhalechina/cpp-llm-engine/blob/main/code/chapter01_tensor_loader/README.md#运行与验证)。
