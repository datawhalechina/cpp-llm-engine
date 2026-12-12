# 04.7 MLA 与权重吸收

标准 MHA/GQA 缓存按注意力头保存 K/V。多头潜在注意力（Multi-head Latent Attention，MLA）改变模型表示，用更小的共享向量保存历史，再通过投影恢复各头的信息。本节以 DeepSeek-V2-Lite 说明压缩缓存和等价计算顺序。

## 压缩缓存怎样保存历史

MLA 展开与权重吸收的矩阵关系见 [`F-ATTN-05`](../reference/formulas.md#f-attn-05)，压缩缓存容量见 [`F-KV-02`](../reference/formulas.md#f-kv-02)。

DeepSeek-V2-Lite 为每个词元保存 512 维潜在 K/V 与 64 维位置键。潜在分支经 RMSNorm，位置键先完成 RoPE，再写入请求缓存；Query 的位置分支也先旋转，非位置分支保持原值。CPU 参考路径在计算时把潜在向量展开成 16 个头各自使用的 128 维非位置键和 128 维值向量。

下式的 `attention_scale` 基础值为 `1/sqrt(128+64)`，真实模型再按 YaRN 配置修正缩放。展开参考路径与权重吸收路径使用相同的缩放值。

```text
隐藏状态
  ├─ Q 投影 -> 每头 [非位置 Q 128 | 位置 Q 64]
  └─ K/V-A 投影 -> [潜在 K/V 512 | 位置 K 64]
                         │
                         ├─ 写入请求级压缩缓存
                         └─ K/V-B 投影 -> 每头非位置 K 128 与 V 128

score = attention_scale * (Q_nope · K_nope + Q_rope · K_rope)
output = softmax(score + causal_mask) @ V
```

位置键由所有查询头共享，非位置键和值向量由每个头自己的上投影权重恢复。持久缓存因此按词元增长 `512 + 64` 个数，而完整展开缓存需要按头保存 K/V。这里减少的是请求生命周期内持续保留的缓存；CPU 参考实现会在一次调用内建立临时展开工作区，以便逐步核对计算。

| 对象 | 持久还是临时 | 当前代码布局 |
| --- | --- | --- |
| 潜在 K/V | 请求级持久状态 | `[S, latent_dim]` |
| 位置 Key | 请求级持久状态 | `[S, rope_dim]` |
| 非位置 K | CPU reference 临时工作区 | `[S,H,qk_nope_dim]` |
| Value | CPU reference 临时工作区 | `[S,H,value_dim]` |
| Query | 当前 Prefill/Decode 步骤 | `[T,H,qk_nope_dim]` 与 `[T,H,rope_dim]` |

![MLA 压缩缓存与展开参考路径：查询和 K/V 独立投影](../assets/diagrams/chapter04-mla-cache-flow.svg)

<a href="https://github.com/datawhalechina/cpp-llm-engine/blob/main/code/chapter04_attention/src/mla_attention.cpp"><code>mla_attention.cpp</code></a> 接收已经投影并完成 RoPE 的查询、低秩缓存和 K/V 上投影权重。测试先通过低秩路径计算结果，再显式展开完整 K/V 并交给标准 CPU 注意力；两条路径逐元素一致。真实量化权重和权重吸收由模型与 CUDA 路径继续连接。

真实模型的捕获入口使用 llama.cpp 回调取得归一化输入、Query、K/V-A、共享位置键、压缩向量、注意力与层输出，与小尺寸算法测试共同核对投影和布局。

## 从展开参考到权重吸收

CUDA 路径继续保留这份压缩状态。`CudaMlaCache` 按请求保存 latent K/V 与共享位置 Key；K/V-B 矩阵由模型权重对象持有，供多个请求复用。

三阶段基线先为每个 `(head, token)` 计算一次分数，再按头归一化为概率，最后让各 Value 维复用概率完成加权和。这样省去为每个 Value 维重算分数的工作，但每个历史词元仍要执行非位置 Key 上投影，Value 阶段也会反复遍历 latent。

权重吸收利用矩阵乘法结合律改变顺序。沿用行向量约定，`c_t[1,512]` 表示词元 `t` 的潜在 K/V；当前头的 `W_K` 和 `W_V` 均为 `[128,512]`，展开值分别为 `c_t @ W_K^T` 与 `c_t @ W_V^T`：

```text
q_absorbed = q_nope @ W_K
score_t = attention_scale * (q_absorbed · c_t + q_rope · k_rope_t)
probability = softmax(score + causal_mask)

c_attended = sum_t(probability_t * c_t)
value_output = c_attended @ W_V^T
```

旧顺序先为每个词元计算 `c_t @ W_K^T`，新顺序只为每个 Query 计算一次 `q_nope @ W_K`；旧 Value 路径为每个输出维和历史词元重复 latent 点积，新路径先把历史聚合成一个 `c_attended`。CUDA 中一个 `(query, head)` 线程块把 512 维 absorbed Query 或聚合 latent 放入 shared memory，再让线程并行处理历史词元或 Value 维。概率工作区、因果遮罩、RoPE 分支和压缩缓存布局保持不变。

DeepSeek CUDA 默认使用权重吸收，三阶段实现保留为数值与性能基线。[权重吸收实验](../reference/experiment_assets.md#exp-gpu-20)固定同一模型和输入，比较候选分数、生成词元与耗时，检验改变计算顺序后的结果和收益。

## 验证

组件测试比较低秩缓存与显式展开结果，默认入口见 [04.4](./04_decoder_layer.md#验证)。真实模型先用两个位置检查投影、缓存追加与历史聚合，再比较权重吸收前后的候选分数和词元；CPU 捕获与 CUDA 首层入口见[代码说明](https://github.com/datawhalechina/cpp-llm-engine/blob/main/code/chapter04_attention/README.md#运行与验证)。

分页 MLA 继续使用压缩载荷，块表与提交回滚在 [07.5 真实模型迁移](../chapter07_kv_cache/05_real_model_migration.md)展开。
