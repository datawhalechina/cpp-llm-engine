# 04.5 接入真实模型：从首层权重到完整解码器

Chapter01 把 GGUF 整理为配置、权重布局和张量对象。本节沿这些对象绑定首层组件，再扩展为 TinyLlama 的 22 层与 Qwen3 的 28 层解码器。真实数值前向使用 Chapter05 的量化线性层。

## Chapter01 提供的配置与权重

模型执行前，加载器已经完成文件解析，解码器按字段取得配置和权重：

| 输入对象 | 提供什么 |
| --- | --- |
| `ModelConfig`、`ModelMetadata` | 词表、隐藏维度、层数、注意力头、RoPE 与 RMSNorm 参数 |
| `DenseDecoderTensorLayout` | 各层主体张量和架构附加张量的位置 |
| 张量映射、`RealDenseLayerWeights` | 权重形状、数据类型、字节存储与已绑定字段 |

权重读取与绑定位于 <a href="https://github.com/datawhalechina/cpp-llm-engine/blob/main/code/chapter01_tensor_loader/src/real_layer_weights.cpp"><code>real_layer_weights.cpp</code></a>。例如 `blk.0` 表示第一个解码器块，绑定后得到该层的归一化、注意力和 FFN 权重。

## 主体权重怎样进入解码器块

TinyLlama 首层有九个主体权重，Qwen3 另有两组按头归一化权重。下表按计算顺序对应到组件：

| 权重字段 | GGUF 张量 | 计算位置 |
| --- | --- | --- |
| `attn_norm` | `blk.0.attn_norm.weight` | 注意力前 RMSNorm |
| `attn_q` / `attn_k` / `attn_v` | `blk.0.attn_q.weight` 等三组投影 | 产生 Q、K、V |
| `attn_q_norm` / `attn_k_norm` | `blk.0.attn_q_norm.weight`、`blk.0.attn_k_norm.weight` | Qwen3 按头 Q/K RMSNorm |
| `attn_output` | `blk.0.attn_output.weight` | 注意力输出投影后接第一次残差 |
| `ffn_norm` | `blk.0.ffn_norm.weight` | FFN 前 RMSNorm |
| `ffn_gate` / `ffn_up` | `blk.0.ffn_gate.weight`、`blk.0.ffn_up.weight` | SwiGLU 的两条升维分支 |
| `ffn_down` | `blk.0.ffn_down.weight` | 降维后接第二次残差 |

归一化、投影、RoPE、GQA 和双残差的顺序由解码器决定，Q4_K/Q6_K 等权重的解码与乘加由 Chapter05 完成。

## 注意力组件对比

Qwen3-0.6B 的 Q 投影有 2048 个值，拆成 16 个 128 维头；K 投影有 1024 个值，拆成 8 个 128 维头。每个头独立计算 RMSNorm，再乘同一组 128 维权重，归一化完成后才执行 RoPE。

旋转位置编码（RoPE）按位置旋转 Q/K 的二维分量，使点积带有相对位置信息。TinyLlama 配对相邻维 `(0,1)、(2,3)`；Qwen3 配对前后半维 `(0,64)、(1,65)`。模型元数据同时决定旋转配对与频率基数，公式见 [F-ROPE-01、F-ROPE-02](../reference/formulas.md#f-rope-01)。

下图沿相同的注意力输入输出，对照 Q/K Norm、投影宽度与 RoPE 配对：

![TinyLlama 与 Qwen3 注意力组件对比](../assets/diagrams/chapter04-llama-qwen-components.svg)

## 从首层到完整模型

TinyLlama 的 `blk.0` 至 `blk.21` 依次执行 22 个解码器块；Qwen3 使用 28 个块。词元嵌入、最终 RMSNorm 和词表投影（LM Head）位于块堆栈之外，最后把隐藏状态转换为候选词元分数。

| 结构 | TinyLlama 1.1B | Qwen3-0.6B |
| --- | ---: | ---: |
| 分词模型 / 词表 | SentencePiece / 32,000 | BPE / 151,936 |
| 解码器块数 | 22 | 28 |
| 隐藏维度 | 2,048 | 1,024 |
| FFN 中间维度 | 5,632 | 3,072 |
| Q 头 / K/V 头 | 32 / 4 | 16 / 8 |
| 头维度 | 64 | 128 |
| Q/K Norm | 无 | 按头 RMSNorm |
| RoPE | 相邻维，基数 10,000 | 前后半维，基数 1,000,000 |

两种模型共享嵌入、解码器堆栈和词表投影的整体顺序，各自的头数、维度和算子由配置选择：

![TinyLlama 与 Qwen3 全模型架构对比](../assets/diagrams/chapter04-llama-qwen-architectures.svg)

<a href="https://github.com/datawhalechina/cpp-llm-engine/blob/main/code/model/src/real_llama_cpu_decoder.cpp"><code>real_llama_cpu_decoder.cpp</code></a> 中，`RealLlamaCpuModel` 持有两种架构共用接口下的只读权重；每个 `RealLlamaCpuContext` 保存一个请求的位置、分层 K/V 和注意力统计。请求销毁只释放自己的上下文，共享模型继续供其他请求使用。

## 怎样核对模型执行

结构检查核对名称、形状、类型和权重字节；数值对照再用同一份量化 GGUF、分词结果和固定提示，比较教程解码器与 llama.cpp 的中间量、候选分数和生成词元。

余弦相似度描述分数整体方向，平均绝对误差与均方根误差描述数值偏差，前五候选与贪心序列观察差异是否改变决策。多层累加后的误差需要结合输出尺度与局部排序判断，具体门槛见[代码说明](https://github.com/datawhalechina/cpp-llm-engine/blob/main/code/chapter04_attention/README.md#运行与验证)。

### 数值通过但首个词元不同怎样定位

先使用同历史对照：每步让两个实现读取相同的参考词元，逐步比较候选分数，找到首次排序变化的位置。重点看第一、第二名的分差，以及争议词元在两边的分数。

自由生成让双方各自选择下一词元，首步分叉后输入历史也可能不同。高余弦或前五候选重合用于描述分布，不能代替连续生成检查；同历史与自由生成使用独立上下文。验收同时要求初次候选分数满足数值门槛、四词元自由贪心序列一致，诊断字段与后续步骤的处理方式见代码说明。

## 验证

```bash
bash code/chapter04_attention/scripts/run_real_structure.sh
```

该入口核对 TinyLlama 首层九个主体权重。首层前向、Qwen3 和完整解码器的运行条件与命令集中在[代码说明](https://github.com/datawhalechina/cpp-llm-engine/blob/main/code/chapter04_attention/README.md#运行与验证)。
