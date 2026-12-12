# 04.0 组装解码器块与注意力

注意力让词元读取序列信息，前馈网络变换每个词元的特征，归一化与残差将它们组合为解码器块。本章先观察小尺寸单层的数据流，再接入真实权重与请求独立的历史 K/V。

![Chapter 04 主图：解码器结构与注意力](../assets/diagrams/chapter04-main.svg)

教学层用 LayerNorm 和 ReLU 拆解结构，真实模型再使用 RMSNorm、SwiGLU、专家路由或压缩注意力。它们共享双残差骨架，具体算子和权重布局随模型变化。

## 正文目录

| 页面 | 核心问题 |
| --- | --- |
| [04.1 多头注意力](./01_multihead_attention.md) | Q/K/V、因果掩码与 GQA 怎样读取当前和历史信息 |
| [04.2 层归一化与激活函数](./02_layernorm_and_activation.md) | 怎样调整特征分布并引入非线性 |
| [04.3 前馈网络](./03_feedforward.md) | 稠密前馈网络与专家网络怎样变换词元特征 |
| [04.4 解码器层](./04_decoder_layer.md) | 怎样组合计算，并分开共享权重与请求状态 |
| [04.5 真实模型接入](./05_real_model_integration.md) | 首层权重怎样进入组件，再组成完整 TinyLlama 与 Qwen3 |
| [04.6 分块注意力与 FlashAttention](./06_tiled_attention.md) | 怎样分块合并 Softmax，减少临时存储并组织 GPU 执行 |
| [04.7 MLA 与权重吸收](./07_mla_and_weight_absorption.md) | 低秩历史怎样减少缓存，投影顺序怎样改变计算成本 |
| [04.8 解码器框架对照](./08_framework_comparison.md) | 成熟框架怎样组织不同模型与设备执行 |

代码结构、源码索引与运行入口见[本章代码说明](https://github.com/datawhalechina/cpp-llm-engine/blob/main/code/chapter04_attention/README.md)。
