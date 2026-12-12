# 04.1 多头注意力

注意力让一个词元根据相关性读取其他位置的信息。本节从查询、键和值的形状出发，说明多头计算、因果掩码，以及当前查询怎样读取历史 K/V。

## Q、K、V 怎样产生输出

查询（Query，Q）与键（Key，K）用于计算相关性，值（Value，V）是加权求和的内容。三者来自输入的三组线性投影。

在等宽多头注意力（Multi-head Attention，MHA）中，输入为 `X[T,D]`，头数为 `H`，每头宽度为 `Dh=D/H`。`D` 须能被 `H` 整除。投影后的 Q/K/V 组织为 `[T,H,Dh]`，各头独立计算：

```text
Q_h, K_h, V_h: [T,Dh]
score_h[T,T] = Q_h @ K_h^T / sqrt(Dh)
weight_h = softmax(score_h + causal_mask)
output_h[T,Dh] = weight_h @ V_h
```

生成模型使用因果掩码：位置 `t` 只读取 `0..t` 的键和值，未来位置在 Softmax 前加上负无穷。各头输出合并为 `[T,D]`，再经过输出投影。

跨章适配器使用词元优先布局 `[B,T,H,Dh]`，同一词元的所有头连续存放。下图上半部分跟踪投影、分头和聚合，下半部分比较多词元预填充与逐词元解码。

![多头注意力的形状、因果掩码与预填充/解码数据流](../assets/diagrams/chapter04-attention-dataflow.svg)

## 分组查询注意力怎样共享 K/V

分组查询注意力（Grouped-query Attention，GQA）使用 `Hq` 个查询头和更少的 `Hkv` 个 K/V 头。`Hq` 是 `Hkv` 的整数倍，每 `Hq/Hkv` 个查询头共享一组 K/V，计算时按头编号找到对应历史。

投影宽度由头数与头维度决定，可以不同于残差隐藏维度。例如 Qwen3-0.6B 隐藏维度为 1024，Q 投影却有 `16×128=2048` 个数值。模型组件和权重形状在 [04.5](./05_real_model_integration.md) 对照；投影、缩放与头映射公式见 [F-ATTN-01 至 F-ATTN-03](../reference/formulas.md#f-attn-01)。

## 从算法镜像进入 C++

下面是 MHA 参考路径的 Python 风格伪代码；辅助函数表示算法动作，输入 Q/K/V 已完成投影。查询偏移 `offset` 把当前输入行映射到序列中的绝对位置：

```python
def attention_reference(query, key, value, causal, offset):
    output = zeros_like(query)
    scale = 1.0 / sqrt(query.head_dim)

    for query_token in range(query.token_count):
        query_position = offset + query_token
        for head in range(query.head_count):
            scores = []
            for key_token in range(key.token_count):
                if causal and key_token > query_position:
                    scores.append(float("-inf"))
                else:
                    scores.append(dot(query[query_token, head],
                                      key[key_token, head]) * scale)

            probabilities = stable_softmax(scores)
            for key_token, probability in enumerate(probabilities):
                output[query_token, head] += (
                    probability * value[key_token, head])
    return output
```


教学 `MultiHeadAttention` 接收 `[T,D]`，由 <a href="https://github.com/datawhalechina/cpp-llm-engine/blob/main/code/chapter04_attention/src/attention.cpp"><code>attention.cpp</code></a> 完成投影、注意力与输出投影。CPU 计算后端按头执行点积、稳定 Softmax 和 Value 聚合。

Chapter02 的张量通过 <a href="https://github.com/datawhalechina/cpp-llm-engine/blob/main/code/chapter04_attention/src/tensor_attention_adapter.cpp"><code>tensor_attention_adapter.cpp</code></a> 传入已投影的 `[T,H,Dh]` 或 `[B,T,H,Dh]`。适配器要求连续 CPU Float32 视图，先计算整批临时结果，成功后再提交输出；非连续视图由调用方先 `contiguous()`。

## 从单次 Attention 进入 KV Cache

预填充一次产生多个位置的 Q/K/V；解码只产生新位置的 Q/K/V。已有 `S` 个位置时，新 K/V 追加到历史末尾，当前查询读取更新后的 `S+1` 个位置。

教学 `KvCache` 用连续数组保存 K/V，`DecoderLayerContext` 保存一个请求在当前层的缓存与位置。注意力读取完整历史，整层成功后再提交候选缓存和输出；组合方式见 [04.4 解码器层](./04_decoder_layer.md)。

用位置 0 和 1 可以检查历史读取：第一个查询只读位置 0，第二个查询读位置 0、1。只有一个可见键时 Softmax 权重恒为 1，两个位置才能观察相关性如何改变历史加权。分页存储的块分配与寻址在 Chapter07 展开。

[04.6 分块注意力与 FlashAttention](./06_tiled_attention.md)继续讨论怎样减少临时分数存储；[04.7 MLA 与权重吸收](./07_mla_and_weight_absorption.md)讨论模型怎样用低秩表示保存历史。
