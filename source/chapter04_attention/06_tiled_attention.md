# 04.6 分块注意力与 FlashAttention

标准注意力先计算分数，再做 Softmax 与 Value 聚合。序列增长时，为每个查询保存完整分数会增加临时存储。本节先用 CPU 分块在线 Softmax 解释状态合并，再看 GPU 怎样组织片上存储与融合计算。

## 分块在线 Softmax 怎样合并状态

三段式实现为一个 query 保存全部 `S` 个 score，再求最大值、指数和与 Value 加权和。分块在线 Softmax 每次只处理 `B` 个 key，并为当前已处理前缀保存三个状态：最大分数 `m`、指数和 `l`、未归一化的 Value 累加向量 `o`。

每个查询头从 `m=-∞、l=0、o=全零向量` 开始。先按因果位置选出可见的 key，再切成非空分块；每块先计算最大值 `m_b`，用 `exp(score-m_b)` 求指数和 `l_b` 与 Value 加权和 `o_b`。没有可见 key 时返回错误。

旧状态与新块使用不同的指数基准。合并时先取共同最大值 `m_new`，再缩放两边的累加值；首块到来时旧状态的系数取零：

```text
m_new = max(m, m_b)
alpha = 0 if l == 0 else exp(m - m_new)
beta = exp(m_b - m_new)
l_new = alpha * l + beta * l_b
o_new = alpha * o + beta * o_b

更新 m, l, o 为 m_new, l_new, o_new
全部可见分块处理完后，output = o / l
```

例如，把分数 `[0,ln(2)]`、标量 Value `[2,5]` 分成两个单元素块。首块得到 `(m,l,o)=(0,1,2)`；合并第二块时 `alpha=1/2、beta=1`，得到 `l=1.5、o=6`，最终输出为 `4`，与完整 Softmax 的 `2/3 + 10/3` 一致。

CPU 参考实现只保存一个分块的分数与 `Dh` 宽累加向量，工作集从随序列长度增长的 `O(S)` 变为 `O(B + Dh)`。

| 对象 | 三段式稳定 Softmax | 分块在线 Softmax |
| --- | --- | --- |
| score 临时空间 | 当前 query 的全部 `S` 个分数 | 最多 `B` 个分数 |
| 数值稳定性 | 全局最大值统一重标定 | 每次合并时重标定旧状态和新块 |
| Value 聚合 | 概率全部得到后再读取 V | 每个块得到指数权重后立即累加 V |
| CPU 教学目标 | 直接、易核对的数值基线 | 验证分块状态和有限工作集 |
| GPU 扩展方向 | 多 kernel 与全局 score workspace | tile、片上存储和融合 Attention kernel |

![分块在线 Softmax 的状态更新与 Value 累加](../assets/diagrams/chapter04-online-softmax.svg)

## 从在线 Softmax 到 FlashAttention

在线 Softmax 解决的是“分块后怎样得到与完整 Softmax 等价的结果”。FlashAttention 还要继续解决 Q/K/V 怎样分块、分块怎样留在片上存储、线程块和 Warp 怎样分工，以及计算和数据搬运怎样重叠。因此，本节的 CPU 分块实现是 FlashAttention 各代共享的数学基础，不等同于某一代 FlashAttention。

| 演进阶段 | 主要解决的问题 | 本教程处理方式 |
| --- | --- | --- |
| FlashAttention-1 | 用分块和在线 Softmax 避免物化完整注意力矩阵，减少 HBM 与片上存储之间的读写 | 讲解分块与在线 Softmax，提供 CPU 参考与 CUDA 教学内核 |
| FlashAttention-2 | 减少非矩阵运算，增加单头跨线程块并行，并调整 Warp 分工 | 概述并行与工作划分；CUDA 连续与分页 K/V 提供 `FA2-inspired` 推理前向实验 |
| FlashAttention-3 | 在 Hopper 上用异步执行、Warp specialization、TMA 和 FP8 提高利用率 | 对照 Hopper 专用的执行设计与硬件前提 |
| FlashAttention-4 | 针对数据中心 Blackwell 的异步 MMA、Tensor Memory 和 2-CTA MMA 重构流水线 | 对照数据中心 Blackwell 的硬件与算法协同设计 |

`FA2-inspired` 表示借鉴分块在线 Softmax、线程块并行和 Warp 工作划分的教学内核，覆盖推理前向、因果掩码和 GQA。官方 FlashAttention-2 还提供反向传播、更广的数据类型、序列形状与硬件调优；这里保留 `inspired` 标识来区分实现范围。

CUDA `compute_online()` 把在线状态合并、键分块和值聚合放进一个计算内核，并省去完整分数工作区。计算内核使用 4 个线程束并行处理 4 个键，再用线程束洗牌完成归约。TinyLlama 的两层和 22 层对照检查隐藏状态、候选分数和贪心词元；多词元预填充则检查批量投影、逐位置 RoPE、K/V 写入和因果注意力。连续缓存追加 K/V，分页缓存根据块表写入物理槽位；分页寻址与事务进入 [`07.4 分页注意力`](../chapter07_kv_cache/04_paged_attention.md)继续学习。

Chapter09 的[融合注意力端到端实验](../reference/experiment_assets.md#exp-gpu-04)分别测量完整张量预填充和一次解码。当前测量中，三阶段路径具有更稳定的端到端结果，因此作为默认实现；融合路径用于观察在线 Softmax、显存访问和计算内核组织的影响。

预填充同时处理多个查询，二维分块和融合计算可以减少分数工作区。单词元解码只有一个查询，瓶颈通常转向读取不断增长的 K/V。Chapter09 因此分别记录两种负载，避免用预填充结果推断解码性能。

论文入口：[FlashAttention-1](https://arxiv.org/abs/2205.14135)、[FlashAttention-2](https://arxiv.org/abs/2307.08691)、[FlashAttention-3](https://arxiv.org/abs/2407.08608)、[FlashAttention-4](https://arxiv.org/abs/2603.05451)。

## 验证

CPU 测试用手算输出、不同分块大小、位置偏移和极端分数，与三段式参考逐元素比较，默认入口见 [04.4](./04_decoder_layer.md#验证)。CUDA 正确性入口见[代码说明](https://github.com/datawhalechina/cpp-llm-engine/blob/main/code/chapter04_attention/README.md#扩展入口)，性能比较按 Chapter09 的固定负载与配对实验进行。
