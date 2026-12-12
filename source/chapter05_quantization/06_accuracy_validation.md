# 05.6 验证量化误差与最终输出

量化验证先确定参考值来自哪里，再比较结果。原始浮点权重与量化权重的差异用于衡量量化损失；同一份量化权重在不同实现间的差异用于检查解码和计算是否正确。Chapter09 再单独测量性能。

## 量化损失与实现误差

| 比较什么 | 固定哪些输入 | 参考值来源 | 能说明什么 |
| --- | --- | --- | --- |
| 量化损失 | 原始浮点权重、激活、量化规则 | 原始浮点权重的 Linear 输出 | 舍入和饱和造成多少变化 |
| 实现误差 | 同一份打包权重、激活、形状 | 独立反量化后计算的输出 | 融合解码、索引和累加是否正确 |

教学 INT8 可以同时保留原始权重与量化结果，分别观察这两类误差。真实 GGUF 对照使用同一份量化模型运行教程实现和 llama.cpp，检查格式解析、模型计算和生成决策；评估相对原始浮点模型的质量损失，还需要原始模型与固定评测集。

下面只检查实现误差：先独立还原同一份权重，再与融合线性层比较。

```python
decoded_weight = dequantize_reference(packed_weight)
reference_output = float_linear(input_tensor, decoded_weight)
actual_output = fused_linear(input_tensor, packed_weight)

max_error = max_abs(reference_output - actual_output)
similarity = cosine_similarity(reference_output, actual_output)
assert max_error <= format_tolerance
assert similarity >= similarity_threshold
```

这段比较省略模型加载、计时和硬件选择，只定义相同输入下的结果关系。不同格式、计算阶段和输出尺度分别记录容差，避免用一个阈值判断所有张量。

## 从局部输出定位误差

先比较 Linear、Attention 或 FFN 输出，找到第一个偏离点；再比较最终候选分数和生成序列，观察差异是否改变模型行为。

| 比较层级 | 输入必须固定 | 主要证据 | 失败时定位 |
| --- | --- | --- | --- |
| block 解码 | packed payload、格式参数 | 逐元素最大误差 | layout、scale、bit unpack |
| Linear | 激活、权重、shape | max/mean error、cosine | 解码或累加顺序 |
| Decoder 中间量 | prompt、模型、backend policy | Attention/FFN 输出差值 | 首个偏离层和 projection |
| 最终生成 | tokenizer、prompt、Sampler | logits 数值指标、greedy token 序列 | 误差传播是否改变决策 |

## 同历史比较与自由生成分别检查什么

真实 Decoder 验收分别记录初次 logits、同历史逐步 logits 和自由贪心序列。同历史对照每步给两边输入相同的参考词元，用于观察量化与累加方式的差异；自由生成则让双方各自选择下一词元，检查差异是否改变实际生成路径。两类结果使用独立 Context。

若第一名不同，先读取双方 Top-5 分数、前两名分差和争议词元在两边的分数。平均误差和余弦描述整体分布，不能排除局部排序错误；分块解码、Linear 和完整模型也不能共用一个误差预算。当前 `gguf_decoder_multilayer` 仍要求四词元序列一致，诊断思路见 [Chapter04 数值验收](../chapter04_attention/05_real_model_integration.md#数值通过但首个词元不同怎样定位)。

## 仓库中的验证证据

Q4_K CPU reference 使用真实 TinyLlama `token_embd.weight` 与 llama.cpp reference 交叉验证；Q6_K 使用 `blk.0.ffn_down.weight` 做同类验证。Q8_0 使用合成 block 和真实 SmolVLM 路径检查 decode-and-dot、embedding-prefill 与完整 Decoder 输出。Q3_K/Q4_K/Q5_0/Q5_1/Q5_K 由固定 block 和 Qwen1.5-MoE 两层对照共同验证；layer-1 的 Q5_0 打包专家 down 和 Q4_K 共享专家 down 会经过同一 Linear policy。

Q2_K 与 IQ4_NL 先用固定 block 检查分组参数和非线性码表，再进入 DeepSeek-V2-Lite 的真实稠密层、MoE 层和 27 层 Decoder。双词元第 1 层输出余弦相似度为 `0.999859`，完整 logits 余弦相似度为 `0.999616`，贪心词元与 llama.cpp 一致。

CUDA MoE 对照进一步检查量化格式进入专家执行后的组合误差。主机计算路由与稳定 Top-K，CUDA 执行命中的 Q2_K Gate/Up、IQ4_NL Down 和共享专家；真实第 1 层路由与 CPU 一致，单独 FFN 输出最大绝对误差为 `5.82e-10`。连接 MLA 与双残差后的整层最大误差为 `9.83e-7`。运行 `CUDA_HOME=/usr/local/cuda-12.8 bash code/engine/scripts/run_deepseek_v2_lite_cuda_moe.sh` 可以复现两级结果。

| 验证对象 | 当前证据 | 通过标准 |
| --- | --- | --- |
| INT8 教学格式 | 固定整数、scale 和预期浮点值 | `q * scale` 与预期一致 |
| Q4_K/Q6_K 解码 | 真实 GGUF payload 对照 reference | 元素数、layout 和数值一致 |
| fused CPU Linear | reference、scalar、AVX2 同输入 | 输出落在格式容差内 |
| 真实 Decoder policy | 固定 TinyLlama prompt，同轮 llama.cpp reference | logits 满足误差阈值、greedy 序列一致、双 Context 相互隔离 |
| Q8_0 多模态路径 | token-prefill 与 embedding-prefill | logits/top-1 一致 |
| Qwen1.5-MoE 混合量化 | Q3_K/Q4_K/Q5_0/Q5_1/Q5_K 专家与共享专家 | Top-K、层输出、logits 和 greedy 词元满足约定 |
| DeepSeek 混合量化 | Q2_K Gate/Up、IQ4_NL Down 与真实 MLA/MoE 层 | 中间 Tensor、27 层 logits 与 greedy 词元满足约定 |

性能 A/B 的硬件、编译器、预热和多轮统计集中在[实验与验证资产索引](../reference/experiment_assets.md)，并由 Chapter09 统一解释。只有机器、模型、形状和计算后端等条件一致的样本才能直接比较耗时。

## 运行验证

```bash
bash code/chapter05_quantization/scripts/run.sh
```

默认测试检查教学 INT8 的舍入、饱和与非法缩放因子，九种格式的分块结果、参考与融合线性层的容差，以及 Chapter02 激活视图、非法形状和载荷、不可用计算后端。示例还输出教学 INT8 的反量化值与线性层结果。

准备好 TinyLlama GGUF 后，继续检查完整解码器：

```bash
bash code/chapter05_quantization/scripts/run_real_decoder.sh
```

该入口比较同轮 llama.cpp 的候选分数与四词元贪心序列，并检查独立请求上下文和词元/嵌入预填充的一致性。
