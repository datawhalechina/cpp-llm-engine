# mmproj 与视觉编码器

mmproj 是独立于语言模型 GGUF 的视觉权重文件。通用 GGUF Reader 先解析元数据和 Tensor 索引，多模态 Schema 再把这些字段转换为 IDEFICS3 配置、视觉层布局和 Projector 布局。

## 从文件索引到视觉模型

| 阶段 | 主要检查 | 产生的对象 |
| --- | --- | --- |
| GGUF 索引 | magic、版本、metadata、Tensor descriptor | 文件结构和数据偏移 |
| 视觉配置 | 图片、Patch、隐藏宽度、头数、层数 | `VisionModelConfig` |
| Tensor 布局 | 名称唯一性、shape、数据类型 | Patch、Block、Post Norm 和 Projector 映射 |
| 权重载荷 | offset、元素数、量化块边界 | 可执行的 F32 或 Q8_0 权重视图 |

Schema 把外部文件格式与执行对象隔开。Reader 不解释 SigLIP 数学，视觉编码器也不直接解析 GGUF 字段；新增文件格式或权重布局时，两侧通过配置与权重视图交接。

![mmproj 从 GGUF 索引到视觉执行契约](../../assets/diagrams/mmproj-loading-contract.svg)

## SigLIP 编码块

Patch/Position Embedding 先把每个 Patch 映射到视觉隐藏宽度并加入位置。SigLIP Block 随后执行标准 LayerNorm、双向多头注意力、GELU 前馈网络和两次残差。

| 顺序 | 输入到输出 | 验证重点 |
| --- | --- | --- |
| Patch + Position | `[tokens, patch_values] -> [tokens, hidden]` | Linear 权重方向与位置行 |
| LayerNorm 1 | hidden -> normalized hidden | epsilon、gamma、beta |
| 双向全注意力 | Q/K/V -> context -> output projection | 多头切分、缩放和稳定 Softmax |
| Residual 1 | input + attention output | shape 与位置保持不变 |
| LayerNorm 2 + MLP | hidden -> intermediate -> hidden | GELU 与两层 Linear |
| Residual 2 | residual 1 + MLP output | 编码块最终输出 |

视觉注意力允许一个 tile 内的每个 Patch 读取全部位置，因此不使用语言 Decoder 的因果遮罩。多图片组批把相同网格的图片打包为 `[B×T,H,D]`；每个 query 只读取同一图片的 `T` 个 key/value。LayerNorm、Linear 和 MLP 可以合并全部 `B×T` 行，Attention 仍必须保留图片边界，否则一张图会读取另一张图的 Patch。

```text
图片 0: token 0 ... T-1   ┐
图片 1: token 0 ... T-1   ├─ packed Linear / MLP
图片 B: token 0 ... T-1   ┘
              ↓
Attention Softmax：每行只覆盖所属图片的 T 个位置
```

![SigLIP 首个 Block 的 CPU 计算路径](../../assets/diagrams/siglip-first-block.svg)

## 视觉 Attention 的线程映射与访存

CUDA 参考实现按 Score、Softmax、Value 三阶段执行。Q/K/V 使用 `[B*T,H,D]` 布局，Score 工作区使用 `[B,T,H,T]`。例如 `T=1024`、`H=12`、Float32 时，Score 工作区每张图需要 `48 MiB`；一次处理四张图就是 `192 MiB`，各层重复使用同一工作区。

| 阶段 | 参考线程映射 | 访存特点 | 显式候选 |
| --- | --- | --- | --- |
| Score | 一个线程计算一个 Q/K 点积，循环读取 D | 相邻线程对应不同 key token，K 地址相隔 `H*D` 个元素 | 一个 Warp 分担同一个点积，各 lane 读取连续的 D 维，再归约 |
| Softmax | 一个线程循环处理一行 T 个分数 | 相邻线程处理不同整行，地址相隔 T 个元素 | 一个 Warp 处理一行，各 lane 按步长 32 读取连续片段并归约最大值与分母 |
| Value | 一个线程计算一个输出维度 | 相邻线程通常读取同一 token 的连续维度 | 本轮保持原实现 |

`ThreeStage` 保留三阶段参考实现，`WarpSoftmax` 只替换归一化线程映射，`CooperativeThreeStage` 再替换 Score 点积映射。三个版本执行相同的双向注意力公式，图片间仍由各自的 T 个位置隔离。候选继续使用完整 Score 工作区，尚未减少二次方存储；它们也不是融合 Attention 或 FlashAttention 的完整实现。

先用独立 CPU 公式验证小形状、非整 Warp 维度和双图片隔离，再在 1024-token 负载下比较相同输入的输出与组件耗时。组件改善后还要进入真实图文服务的端到端 A/B，才能决定是否替换默认路径。

服务 A/B 前，基线与候选先分别复用同一模型和工作区连续处理多批请求，检查输出、请求执行器销毁和累计计数。通过后再固定单批负载，交替切换执行顺序进行计时。这样可以把跨批状态错误与性能变化分开；不同版本修正过流依赖或工作区管理后，应在同一版本上重测两条路径，而不是直接沿用旧比例。

继续验收时还要改变图片、问题长度和生成上限。图片改变视觉嵌入，问题改变语言 Prefill 序列，较长生成则让同一请求经历更多次 K/V 追加和跨批 Decode。生成上限不是必须生成的数量：遇到 EOS 应正常结束，再按实际词元数检查位置与计数；CPU、CUDA 和服务输出仍需逐词元一致。

[真实服务对照](../../reference/experiment_assets.md#exp-mm-cuda-05)进一步显示：将一行 Softmax 交给一个 Warp，可以缩短该阶段的归约与访存时间；相同设备上再比较端到端样本，才能知道它对整体服务的影响。Score 和 Value 仍单独执行，完整分数矩阵也仍存在。当前保留显式候选，默认使用三阶段基线，服务稳定性继续单独复核。

## 为什么逐层加载

教学 CPU 路径把 Q8_0 权重解码为 Float32 参考值。若同时展开全部视觉层，会长期持有大量临时权重；weight provider 因此按层执行：

```text
加载第 i 层权重 -> 执行 Block -> 保留 hidden states -> 释放该层权重
```

CUDA 路径保留量化载荷并由融合 GEMV 解码，同时使用两个隐藏状态缓冲区交替承接层输出，跨层复用工作区。两种路径的资源策略不同，但逐层 shape、最终 Post Norm 和输出语义一致。

![SigLIP 视觉编码器的逐层权重执行](../../assets/diagrams/siglip-encoder-streaming.svg)

CPU、NumPy 与 CUDA 的固定误差、checksum 和资源结果统一查 [VAL-MM-01、VAL-MM-02 与 VAL-MM-CUDA-03～11](../../reference/experiment_assets.md#多模态cuda-与正确性资产)。其中完整 CUDA tile 执行 1024 个 Patch，并由 Projector 输出 64 行语言宽度向量；双图片入口在一次 packed forward 中处理 2048 个 Patch，并保持两份输出隔离。下一步进入[投影层与运行时交接](./03_runtime_handoff.md)。
