# 04.3 前馈网络

注意力在词元之间传递信息，FFN 则独立变换每个词元的特征。教学实现先用两个线性层和 ReLU 建立可运行结构，真实 TinyLlama 再用门控、升维、降维投影和 SwiGLU 对齐模型权重。

## 从隐藏维升维再降维

设输入为 `[T,D]`，中间维度为 `F`。标准两层 FFN 的形状流程是：

```text
输入 [T,D]
  -> fc1[D,F]
  -> hidden [T,F]
  -> ReLU
  -> activated [T,F]
  -> fc2[F,D]
  -> 输出 [T,D]
```

中间维度扩大了单个词元可使用的特征空间，但不会改变词元数。`FeedForward(4,8)` 因此把 `[2,4]` 暂时变为 `[2,8]`，再恢复为 `[2,4]`，以便与残差分支逐元素相加。

<a href="https://github.com/datawhalechina/cpp-llm-engine/blob/main/code/chapter04_attention/src/feed_forward.cpp"><code>feed_forward.cpp</code></a> 直接表达这三个步骤：

```cpp
Tensor hidden = fc1_.forward(input);
Tensor activated = apply_activation(hidden, ActivationKind::Relu);
return fc2_.forward(activated);
```

两个线性层复用 <a href="https://github.com/datawhalechina/cpp-llm-engine/blob/main/code/chapter04_attention/src/linear_layer.cpp"><code>linear_layer.cpp</code></a>。`forward()` 接收 Chapter04 的教学张量；`try_forward()` 接收公共只读输入视图和可写输出视图，因此 Chapter02 张量可以进入同一线性计算。两条入口都要求 CPU Float32、二维连续布局和匹配的输入输出形状；非连续输入由调用方先执行 `contiguous()`。

线性层、LayerNorm、ReLU、残差相加和完整 FFN 均提供公共视图接口。Chapter04 教学张量负责原有入口和中间结果的存储所有权，公共视图负责跨章传递布局与数据引用。

## 从教学 FFN 到真实 SwiGLU

TinyLlama 的 FFN 使用三组权重，并在两个升维分支之间执行逐元素门控：

SwiGLU 的 gate、up、down 计算与代码归属见 [`F-FFN-01`](../reference/formulas.md#f-ffn-01)。

```text
gate = gate_proj(x)
up = up_proj(x)
hidden = SiLU(gate) * up
output = down_proj(hidden)
```

| 对照项 | 教学 `FeedForward` | TinyLlama 真实 FFN |
| --- | --- | --- |
| 升维投影 | `fc1` | `gate_proj`、`up_proj` |
| 激活 | ReLU | SiLU |
| 门控乘法 | 无 | `SiLU(gate) * up` |
| 降维投影 | `fc2` | `down_proj` |
| 权重数据 | 教学 Float32 参数 | GGUF Q4_K/Q6_K 权重 |

两条路径保留的共同约束是：词元数不变，最终隐藏维恢复为 `D`，输出才能进入残差加法。真实路径位于 `RealLlamaCpuContext`，量化线性层复用 Chapter05 计算后端；教学 `FeedForward` 保持小尺寸和可读性。

## 从稠密 FFN 到混合专家 FFN

稠密 FFN 让每个词元经过同一组 Gate、Up 和 Down 权重。混合专家（Mixture of Experts，MoE）保留 SwiGLU 计算，但先让 Router 为每个词元打分，只执行分数最高的 `K` 个专家：

```text
router_logits = x @ router_weight
selected = stable_top_k(router_logits, K)
route_weights = softmax(router_logits[selected])
selected_output = sum(route_weights[i] * expert_i(x))
shared_output = sigmoid(shared_router(x)) * shared_expert(x)
output = selected_output + shared_output
```

这里的稳定 Top-K 表示分数相同时优先选择编号较小的专家，使测试和不同运行环境得到相同路由。教学实现对选中专家重新归一化，便于观察加权和；Qwen1.5-MoE 和 DeepSeek-V2-Lite 都先对全部专家做 Softmax，再保留 Top-K 概率，因此选中权重之和通常小于 1。Qwen1.5-MoE 用单独门控控制共享专家贡献，DeepSeek-V2-Lite 则把共享专家输出直接相加。真实适配器根据模型元数据选择这两种共享专家语义。

<a href="https://github.com/datawhalechina/cpp-llm-engine/blob/main/code/chapter04_attention/src/moe_feed_forward.cpp"><code>moe_feed_forward.cpp</code></a> 使用小尺寸 Float32 权重完整执行这条计算链，并把每个词元的专家编号和路由权重保存在 `MoeRoute` 中。真实路径由 <a href="https://github.com/datawhalechina/cpp-llm-engine/blob/main/code/model/src/real_moe_feed_forward.cpp"><code>real_moe_feed_forward.cpp</code></a> 连接 Chapter01 的三维打包专家权重与 Chapter05 的量化线性层。Qwen1.5-MoE 使用 60 选 4 和 Q3_K/Q5_K 等格式；DeepSeek-V2-Lite 使用 64 选 6，专家 Gate/Up 为 Q2_K、Down 为 IQ4_NL，共享专家输出直接相加。

![MoE 路由、专家分发与合并](../assets/diagrams/chapter04-moe-routing.svg)

## 多词元怎样按专家分组

逐词元执行时，每个词元都可以独立完成 Top-K 和专家计算，但会反复定位相同专家的权重。多词元路径先计算所有路由，再建立 `expert -> [(token, route_slot)]` 分发表：

```text
token hidden
  -> Router + Top-K
  -> 按 expert_id 分组
  -> 每个活跃专家处理自己的 token
  -> 乘路由权重并合并回原 token 顺序
  -> 加入每个 token 的共享专家输出
```

`run_real_moe_feed_forward_batch()` 返回分配项数量、活跃专家数和单个专家接收的最大词元数。CPU 实现复用每个专家的打包权重视图，并把同一专家接收的输入交给批量线性层。Q3_K/Q5_K 后端每次解码一个量化块，再同时累加多个输入行。该标量 CPU 实现展示按专家分组和权重复用；GPU 分组 GEMM 还会增加并行矩阵计算。

多个请求一起 Decode 时，每个请求保持独立序列，并从自己的历史 K/V 计算 Attention。教程先按请求完成当前解码层的 Attention，再把同一解码层的 FFN 输入放进共同的专家分发表；专家输出随后按请求拆回。这样可以跨请求复用专家权重，同时保持请求之间的 K/V 隔离。

CUDA 张量预填充还要处理数据布局。逐行基线把连续 `[T,D]` 张量拆成 `T` 个行对象，再为每个专家重新打包，最后把专家输出下载到主机完成加权合并。打包分发路径保持 `[T,D]` 连续：设备按行索引收集命中同一专家的词元，Gate、Up、Down 完成后再按路由权重散回原行。

设备路由路径把 Router 点积、全专家 Softmax、稳定 Top-K 和权重缩放放进同一个 CUDA 计算核。选中权重是否再次归一化由模型元数据的 `expert_weights_normalize` 决定，最终缩放由 `expert_weights_scale` 决定；两者与 CPU 路径一致。每个词元只回传 `K` 个专家编号和权重，Host 据此建立专家分组；回传规模从 `T×D` 降为 `T×K`。默认路径随后把行号和权重交给设备端 gather/scatter。

设备分组候选让每个专家按固定顺序扫描 `T×K` 路由表，在设备内生成行号、权重和计数，从而省去每个专家的分组元数据上传。其工作量随专家数增加，主机仍需读取专家计数来选择工作区。该实现用于比较传输减少量与端到端时间；完整路由公式见 [F-FFN-02](../reference/formulas.md#f-ffn-02)。

在解码器中，注意力和 FFN 各自位于一条残差支路：

```text
x = x + Attention(Norm(x))
x = x + FFN(Norm(x))
```

因此 FFN 的输入输出形状是否一致不是实现细节，而是残差连接成立的前提。

## 验证路由与分组结果

组件测试先用小尺寸权重检查并列分数的 Top-K 选择、路由权重、共享专家合并，以及分组执行与逐词元执行的一致性。测试入口与其余解码器组件统一放在 [04.4](./04_decoder_layer.md#验证)。

真实模型需要分开检查局部误差与累计误差。局部比较把 llama.cpp 的上一层输出交给当前层，定位本层的注意力、路由或专家计算；累计比较使用教程自己的上一层输出，观察误差跨过 Top-K 边界后怎样影响后续专家选择。

CPU/CUDA 对照进一步核对专家编号、权重、FFN 输出和完整层输出。请求位置只在整层成功后推进，失败时回退该层新增 K/V。真实 Qwen1.5-MoE 与 DeepSeek-V2-Lite 的运行入口见[代码说明](https://github.com/datawhalechina/cpp-llm-engine/blob/main/code/chapter04_attention/README.md#运行与验证)，传输量和配对性能样本见[专家分组实验](../reference/experiment_assets.md#exp-gpu-31)。
