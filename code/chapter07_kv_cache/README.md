# Chapter 07 代码：分页 KV Cache

本目录把逻辑词元位置映射到固定大小物理块，并保存每层真实 K/V。先阅读 [`Chapter07 导读`](../../source/chapter07_kv_cache/next/intro.md)，再沿事务接口进入源码。

## 代码架构

`KvCacheTransaction` 是 Chapter08 和 Chapter10 可见的资源接口，提供预留、提交、裁剪、释放和只读定位。`KvBlockPool` 管理 `request_id -> BlockTable`、物理块引用计数与空闲状态；`CpuPagedKvCache` 保存标准 GQA key/value，`CpuPagedMlaCache` 保存 MLA 的压缩 latent K/V 与 RoPE key。两种数据面使用同一事务接口和逐层写入规则。`RadixPrefixCache` 通过 `PrefixBlockStore` 操作 CPU 或 CUDA 块所有权，按词元路径索引完整 K/V 块，让新请求挂接只读前缀后继续写入私有后缀。

`revision()` 提供缓存控制面修订号，由块池修改页表或引用计数时递增，两种 CPU 数据面转发同一块池修订号。Chapter08 保存它与缓存对象身份、物理映射，识别释放后又分配到原物理块的旧计划；该编号用于单线程计划失效检查，不是并发锁或 K/V 数值校验和。

```text
Chapter08 / Chapter10
          │ KvCacheTransaction
          ▼
 reserve -> write layer -> Attention reads written reserved slots
    │              │
    │         all layers complete -> commit readable history
    └──── failure: trim ─────────────┘
                   │
         terminal: release request references; reclaim final-owner blocks
```

预留只增加容量；普通读取只访问已提交历史，事务内部可通过 reserved 读取接口访问当前层已写入的槽位，所有层写完才能提交。块池记录完整块的提交状态，挂接和保留前缀只接受完整已提交块；CPU 数据面还检查每层写入标记。有多个引用的块保持只读，裁剪成半块会被拒绝，调用方可以释放引用或保留完整块，不提供写时复制。

共享前缀块由索引和请求页表分别持有引用。CPU 在串行释放调用内降低引用并清理归零块；CUDA 在归还最后引用前清块并同步。`release_after_payload_cleanup()` 只有在清块和同步成功后才释放页表，失败时保留所有权供调用者重试。Chapter06 产生词元，Chapter08 选择下一步请求，本章不决定调度顺序。

`RadixPrefixCache` 只负责匹配、块引用、命中统计和叶端 LRU 淘汰，不直接修改 Request 或模型 Context。Engine 的 CPU/CUDA Factory 持有索引，并通过 Chapter06 的生命周期钩子完成三方同步；Chapter10 准入时只估算命中，提升运行时才采用真实前缀，终态释放前发布完整块。请求引用计数会固定活跃共享块，容量重试只回收索引独占的叶端块。

`PrefixMatch` 绑定索引实例、索引修订号和匹配的词元路径。挂接时重新核对物理映射，拒绝来自其他实例、被改写或在发布/淘汰/清理前取得的旧匹配。匹配结果本身不固定物理块，索引引用负责固定；需要跨索引修改保存命中时，应重新匹配后再挂接。

`clear()` 返回清理是否全部成功；部分失败时已成功释放的节点被删除，剩余引用和准确计数保留，`healthy()` 为 false，索引暂停匹配、发布和挂接，允许重试 `clear()`。析构采用不抛异常的尽力清理，失败会输出诊断；析构后仍未释放的引用只能随底层存储一起销毁，调用方不能把该存储当成可复用的健康缓存。长期服务应在销毁索引前显式检查 `clear()`，而不是依赖析构恢复错误。

淘汰同时剪除无缓存块的空词元分支，`node_count()` 统计根节点以外的索引节点。查找淘汰候选、清理和销毁均用迭代遍历，避免长提示词导致递归栈增长。发布中途失败可能留下已成功保留的较短前缀；未持有块的尾部分支会删除。块池分配慢路径则先构造完整页表，再更新引用，内存分配异常保持原页表、引用和修订号不变。

当前分页载荷有标准 GQA K/V 与压缩 MLA 两种布局。模型复用 BlockTable 和事务语义，具体载荷由注意力结构决定：

| 模型路径 | K/V 表示 | 当前接入状态 |
| --- | --- | --- |
| TinyLlama | `[layer, token, kv_head, head_dim]` 标准 K/V | CPU/CUDA 分页、Radix 和真实模型证据完整 |
| Qwen3 | 与 TinyLlama 相同的标准 GQA K/V | 可复用 Llama 数据面接口，当前没有独立分页 golden |
| Qwen1.5-MoE | 标准分层 K/V，FFN 改为专家结构 | 当前 MoE Factory 使用请求 Context，尚未绑定分页 payload |
| DeepSeek-V2-Lite | 低秩 latent K/V 加共享位置 Key | CPU 分页组件已实现，CPU Factory 仍使用连续 Context；CUDA 已完成直接页表读取、真实 Context 绑定、27 层等价性、双请求提交和终态释放 |

## 阅读顺序与资产

| 顺序 | 文件或对象 | 阅读重点 | 对应验证 |
| --- | --- | --- | --- |
| 1 | `block_table.h` | `KvCacheTransaction`、逻辑位置和事务接口 | 四个专项测试共同验证 |
| 2 | `block_table.cpp` | 块池预留、提交、失败原子性和回收 | `chapter07_block_pool_test` |
| 3 | `paged_kv_cache.cpp` 的写入与提交 | payload 可见性、逐层完成条件和批量原子性 | `chapter07_paged_kv_cache_test` |
| 4 | `paged_mla_cache.cpp` | 压缩 latent K/V 与 RoPE key 怎样跨物理块保存 | `chapter07_paged_mla_cache_test` |
| 5 | `trim_to_tokens()`、`release()` | 清理发生在物理块重新可用之前 | 裁剪与释放复用用例 |
| 6 | `attention()` | 根据块表直接读取跨块 K/V，并与连续参考比较 | 跨块 GQA 数值用例 |
| 7 | `radix_prefix_cache.h/.cpp`、`PrefixBlockStore` | 最长块对齐前缀、跨后端块所有权、共享引用和私有后缀 | `chapter07_radix_prefix_cache_test` |
| 8 | `cuda_paged_mla_cache.*`、`mla_attention_backend.cu` | 设备压缩载荷和直接页表寻址 | `cpp_llm_engine_cuda_paged_mla_cache_test` |
| 9 | `run_real_paged_kv.sh` | TinyLlama 连续 Context 与分页 Context 的交接 | `real_tinyllama_paged_kv_test` |

## 运行与验证

从仓库根目录运行默认 CPU 入口：

```bash
bash code/chapter07_kv_cache/scripts/run.sh
```

CTest 应通过块池、标准分页 K/V、分页 MLA 和 Radix 前缀缓存四项测试。它们分别固定控制面接口，验证两种 payload、Attention 与失败原子性，并证明共享块不会因单个请求结束而提前释放。块池还运行固定种子的事务状态机，持续检查容量守恒、所有权唯一性和失败不改状态；Radix 用例组合发布、挂接、私有后缀、裁剪、释放和淘汰。测试对象保持单线程，避免把上层执行器的同步策略混入缓存契约。

异常测试在测试程序中定点触发真实 `bad_alloc`，检查初次分配、扩容、共享挂接和前缀发布；生产实现不依赖测试分配器。前缀测试还覆盖源请求共享保护、旧匹配/外来匹配、未写入块、清理返回失败或抛异常、显式重试、一千轮换前缀后的零节点，以及 4096 词元深路径的迭代清理。运行 `npm run test:fault-injection` 可同时检查块池与前缀清理的严格警告和 UBSan。

已准备 TinyLlama 模型和 llama.cpp CPU 构建时，再运行真实模型验收：

```bash
bash code/chapter07_kv_cache/scripts/run_real_paged_kv.sh
```

输出中的 `paged_kv_real_match: true` 证明固定 prompt 下连续/分页 logits 与 token 一致，并检查错误位置、非法 token、回滚和终态释放；`radix_context_match: true` 证明目标请求采用共享前缀后只计算私有后缀，`radix_eviction_match: true` 证明零空闲块时可回收索引独占后缀并保持结果一致。

## 扩展入口

CUDA 路径已在 `code/cuda` 分别实现标准 GQA 和压缩 MLA 的共享分页 payload。两种 Attention backend 都按 BlockTable 直接读取物理槽位，不先拼接连续缓存。Llama Factory 连接 Radix 匹配与淘汰；DeepSeek Factory 连接请求绑定、预留、整批提交、失败裁剪和终态清块。真实 DeepSeek GPU 验收入口位于 `code/engine/scripts/run_deepseek_v2_lite_cuda_runtime.sh`，以连续/分页 logits、双请求批提交和终态零占用为通过条件。

当前连续与分页 payload 都保存浮点 K/V。K/V Cache 量化仍需增加每层或每块 scale metadata、低精度 payload、事务一致性检查、Attention 读取 backend 和长上下文误差测试；BlockTable 与引用计数接口应保持不变。

核心缓存对象本身不提供跨线程锁。当前 ServiceCore 与执行器负责串行化同一请求的状态迁移；若以后允许多个工作线程直接操作同一个块池，需要在资源所有者一侧增加同步，而不是把调度锁混入页表和数值数据面。
