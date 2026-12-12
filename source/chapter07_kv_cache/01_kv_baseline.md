# 07.1 从 K/V 形状到连续缓存

Chapter06 已经固定 Prefill 与 Decode 的执行顺序。模型若不保存历史 key 和 value，每次 Decode 都要重新计算整个前缀。本节先确定缓存保存什么，再用连续存储建立分页实现的数值基线。

## 缓存系统怎样分层

缓存既要保存数值，也要管理地址、共享引用和写入进度。阅读时可以分别追踪这些工作：

| 部分 | 负责什么 | 正文位置 |
| --- | --- | --- |
| 连续缓存 | 按词元位置保存历史 K/V，提供数值参考 | 本节 |
| 块分配与地址映射 | 用块表（`BlockTable`）和块池（`KvBlockPool`）分配物理块，记录逻辑位置与引用计数 | [07.2 块表与物理内存](./02_block_mapping.md) |
| 写入事务 | 预留容量、逐层写入、提交结果，失败时回滚或裁剪 | [07.3 分页 K/V 事务](./03_paged_transaction.md) |
| 分页存储与读取 | 按层、物理块和槽位保存标准 K/V，或 MLA 的低秩 K/V 与位置键 | [07.3](./03_paged_transaction.md)、[07.4](./04_paged_attention.md) |
| 前缀复用 | 用 Radix 前缀索引找到可共享的完整块，并保留活跃请求引用 | [07.6 前缀复用](./06_production_extensions.md) |
| 低精度表示 | 用低精度数据与缩放参数保存历史，学习容量与误差的取舍 | [07.6 K/V 量化原理](./06_production_extensions.md) |

连续与分页是两种存储布局，标准 K/V 与 MLA 是两种缓存内容；Radix 前缀缓存在物理块共享之上，按词元序列寻找最长的完整块前缀。CPU 与 CUDA 可以复用块表和提交规则，分别实现数据读写。真实模型的接入在 07.5 展开，低精度缓存在 07.6 介绍原理。

## Attention 保存什么

设一层使用 `Hkv` 个 K/V 头，每个头宽 `Dh`，已经提交 `S` 个词元。key 和 value 的逻辑形状相同：

```text
K: [S, Hkv, Dh]
V: [S, Hkv, Dh]
```

Prefill 一次产生多个位置；Decode 每次追加一个位置。本节标准 GQA 路径保存投影并应用 RoPE 后的 key，以及投影后未应用 RoPE 的 value，不保存 query 和 Attention 输出。完整公式见[公式表 F-KV-01](/reference/formulas#f-kv-01)。

TinyLlama 使用分组查询注意力（GQA）。当 `Hq = 4`、`Hkv = 2` 时，query head 0、1 共用 KV head 0，query head 2、3 共用 KV head 1。因此每个词元占用的缓存宽度是 `Hkv * Dh`，而不是 `Hq * Dh`。

| 阶段 | 本次新 K/V | 提交后的缓存 | 当前 query 读取范围 |
| --- | --- | --- | --- |
| Prefill `S` 个词元 | `[S, Hkv, Dh]` | `[S, Hkv, Dh]` | 每个位置的因果前缀 |
| 第一次 Decode | `[1, Hkv, Dh]` | `[S+1, Hkv, Dh]` | 位置 `0..S` |
| 第 `g` 次 Decode | `[1, Hkv, Dh]` | `[S+g, Hkv, Dh]` | 位置 `0..S+g-1` |

## 连续缓存怎样寻址

Chapter04 的 `KvCache` 按 `[token, kv_head, head_dimension]` 保存数据。词元位置 `t`、K/V 头 `h`、头内维度 `d` 的元素偏移为：

```text
offset = (t * Hkv + h) * Dh + d
```

key 和 value 分别使用一块连续 `float` 存储。`append` 只在容量足够时复制新行并增加有效长度；`clear` 将有效长度重置为 0，不必清空全部内存，因为 Attention 只读取有效范围。实现见 <a href="https://github.com/datawhalechina/cpp-llm-engine/blob/main/code/chapter04_attention/src/kv_cache.cpp"><code>kv_cache.cpp</code></a>。

真实模型中，`RealLlamaCpuModel` 保存多请求共享的只读权重，`RealLlamaCpuContext` 保存单请求的位置与每层 K/V。连续存储便于核对地址和数值，但不同请求的闲置容量无法直接互相借用，这正是分页缓存要解决的问题。

| 对象 | 生命周期 | 保存内容 |
| --- | --- | --- |
| `RealLlamaCpuModel` | 多请求共享 | 量化权重和模型配置 |
| `RealLlamaCpuContext` | 单请求独占 | position、每层 K/V、执行统计 |
| `Request` | 单请求独占 | prompt、输出词元和终态 |

缓存占用随已提交序列长度增长。连续布局通常按最大容量预留，分页布局则按需增加物理块；量化权重只减少模型权重存储，并不会自动缩小 K/V、Workspace 或运行时元数据。判断“内存为什么继续增长”时，应分别核对权重、每层 K/V、临时 Workspace 和并发请求数。

请求完成、取消、超时或失败后都要释放其缓存引用。连续缓存可以重置有效长度，分页缓存需要归还 BlockTable 持有的块；具体引用计数和前缀保留进入 `07.6` 再展开。

## 验证连续基线

先验证连续 K/V 的追加、容量拒绝与 Attention 读取；真实模型构建目录已存在时，再检查两个请求不会共享 Context。

```bash
cmake -S code/chapter04_attention -B /tmp/cpp-llm-chapter07-baseline \
  -DCMAKE_BUILD_TYPE=Release
cmake --build /tmp/cpp-llm-chapter07-baseline \
  --target chapter04_attention_test -j2
ctest --test-dir /tmp/cpp-llm-chapter07-baseline \
  -R '^chapter04_attention_test$' --output-on-failure
```
