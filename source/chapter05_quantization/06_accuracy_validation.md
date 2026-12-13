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
| 量化块解码 | 打包权重、格式参数 | 逐元素最大误差 | 字节布局、缩放因子、位解包 |
| 线性层 | 激活、权重、形状 | 最大误差、平均误差、余弦相似度 | 解码或累加顺序 |
| 解码器中间量 | 输入词元、模型、计算后端 | 注意力与前馈网络输出差值 | 首个偏离层和投影计算 |
| 最终生成 | 分词器、输入文本、采样器 | 候选分数数值指标、贪心词元序列 | 误差传播是否改变决策 |

## 同历史比较与自由生成分别检查什么

真实 Decoder 验收分别记录初次 logits、同历史逐步 logits 和自由贪心序列。同历史对照每步给两边输入相同的参考词元，用于观察量化与累加方式的差异；自由生成则让双方各自选择下一词元，检查差异是否改变实际生成路径。两类结果使用独立 Context。

若第一名不同，先读取双方 Top-5 分数、前两名分差和争议词元在两边的分数。平均误差和余弦描述整体分布，不能排除局部排序错误；分块解码、Linear 和完整模型也不能共用一个误差预算。当前 `gguf_decoder_multilayer` 仍要求四词元序列一致，诊断思路见 [Chapter04 数值验收](../chapter04_attention/05_real_model_integration.md#数值通过但首个词元不同怎样定位)。

## 仓库中的验证证据

本章先用固定量化块检查九种格式，再比较相同输入下的参考与融合线性层。TinyLlama、Qwen1.5-MoE、DeepSeek-V2-Lite 和 SmolVLM 的模型级对照继续检查这些格式进入解码器后的组合误差。

测试划分与真实模型命令见[本章代码说明](https://github.com/datawhalechina/cpp-llm-engine/blob/main/code/chapter05_quantization/README.md#运行与验证)，模型中间量和数值结果见[模型代码说明](https://github.com/datawhalechina/cpp-llm-engine/blob/main/code/model/README.md#所有权与执行边界)。性能实验的条件与样本统一由 [Chapter09](../chapter09_performance/README.md) 和[实验资产索引](../reference/experiment_assets.md)介绍。

## 运行验证

```bash
bash code/chapter05_quantization/scripts/run.sh
```

看到 CTest 全部通过，表示教学 INT8、九种 GGUF 格式及线性层对照通过本章默认测试；真实模型对照按上面的代码说明继续进行。
