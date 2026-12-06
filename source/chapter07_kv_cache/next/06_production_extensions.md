# 07.6 前缀复用与生产扩展

多个请求具有相同提示词（prompt）时，`RadixPrefixCache` 可以索引已经计算并提交的完整 K/V 块。当前 TinyLlama CPU/CUDA Factory 已把它接到标准 GQA 分页载荷：请求命中后引用这些只读块，只为未命中的后缀分配私有块和执行计算。分页 MLA 复用了块表事务，但尚未接入这套前缀索引。

## 前缀复用增加什么

索引沿词元逐个匹配，只在块边界记录可共享结果。假设块大小为 4，命中 6 个词元时只能复用前 4 个；剩余 2 个仍需计算。这样不会让两个请求共享一个仍可能继续写入的半满块。

`KvBlockPool` 为每个物理块维护引用计数。Radix 索引持有一份引用，每个挂接的请求再持有一份。`PrefixBlockStore` 隔离索引与载荷：CPU 在最后一个引用释放后清理主机 K/V，CUDA 在降低最后一个引用前异步清理设备物理块。请求释放不会破坏索引或其他请求正在读取的共享前缀。

因此请求结束后仍有物理块占用不一定是泄漏：先检查请求引用是否已归还，再检查 Radix 索引是否为了后续复用持有独立引用。只有没有任何所有者却仍无法回收，才属于资源释放错误。

命中后必须同时推进三份状态：`BlockTable` 挂接共享物理块，`Request` 跳过已完成的 Prefill 词元，模型 `Context` 从同一位置继续写 K/V。只修改其中一份会造成位置错位，后续 Attention 会读取错误历史或重复计算前缀。

匹配结果还必须有有效期。物理块 0 今天可能保存前缀 A，淘汰后又用于前缀 B，因此块编号和长度相同不能证明内容仍是 A。`PrefixMatch` 绑定索引实例、索引修订号和词元路径，挂接时重新检查物理映射；发布、淘汰或清理后需要重新匹配。匹配结果不额外持有块引用，索引引用负责固定内容，挂接成功后才增加请求引用。两步调用仍按单线程顺序执行，多线程扩展需要保护匹配到挂接的整个过程。

只共享已提交完整块还要配合源请求保护：多个引用存在时，源请求也不能把完整共享块裁成可写半块。当前实现拒绝这种裁剪，并拒绝写入共享块；调用方可以保留完整块或释放自己的引用。写时复制可以作为后续扩展，不能通过取消只读检查来模拟。

CPU 与 CUDA 执行器工厂都提供“估算”和“采用”两个入口。准入阶段遍历 Radix 路径并估算收益；请求获得运行槽时重新查询、增加块引用并采用真实前缀，在释放前发布可共享完整块。实现保留至少一个私有提示词词元，因为 K/V 载荷不保存最后一次前向传播产生的候选分数；执行这个后缀才能得到首个生成词元。块池容量不足时，索引按最近使用时间从叶端后缀开始淘汰；运行请求仍在引用的块受到保护，较短的可达前缀也得以保留。Chapter08 消费“命中多少词元”和“还需多少块”，K/V 数值仍由缓存数据面管理。

![Radix 命中怎样进入请求与模型上下文](../../assets/diagrams/chapter07-radix-adoption.svg)

| 步骤 | 状态变化 | 要解决的问题 |
| --- | --- | --- |
| 匹配 | 沿词元路径找到最长的完整块前缀 | 新请求可以跳过多少预填充计算 |
| 挂接 | 请求页表增加共享块引用 | 多个请求怎样安全读取同一前缀 |
| 采用 | 同步推进块表、请求进度和模型位置 | Attention 从正确的绝对位置继续 |
| 淘汰 | 从最久未使用的叶端块开始回收 | 容量不足时怎样保留仍在使用的前缀 |

TinyLlama CPU/CUDA 已完成这四步以及“准入时估算、运行时重新采用”的连接。MLA 分页数据面目前复用块表事务，前缀索引还需要补共享块所有权接口和 DeepSeek 模型级验证。

## 淘汰与清理怎样处理失败

淘汰块时同时剪掉不再持有缓存块的空词元分支，否则设备块虽然归还了，主机索引仍会随不同提示词增长。`node_count()` 与 `cached_blocks()` 分别观察索引元数据和缓存块；一千轮不同前缀的发布、释放与淘汰后，两者都应回到零。长词元路径使用迭代遍历和清理，避免递归销毁占用过深调用栈。

`clear()` 返回是否完全清理。若第二个块释放失败，第一个已释放块保持完成，剩余块保留引用，节点和缓存计数随实际结果更新。索引进入不健康状态，暂停匹配、发布和挂接；调用方可以重试 `clear()`。发布失败则可能保留此前已成功共享的较短前缀，尚未持有块的尾部分支会删除。

长期服务应在销毁索引前显式检查清理结果。析构仅做不抛异常的尽力清理并输出失败诊断，不能代替错误恢复；若析构时仍未清理成功，底层缓存存储也必须一起废弃和销毁，不能继续作为健康块池复用。CUDA 清块或同步失败时尤其需要保留所有权，避免其他请求得到部分清零的旧块。

## K/V Cache 量化改变什么

权重量化压缩长期只读参数，K/V Cache 量化压缩请求执行时不断增长的历史状态。Decoder 先计算当前 token 的 key/value，再在写入连续或分页缓存前量化；Attention 读取时可以先反量化，也可以由专用 kernel 直接消费低精度 K/V。

scale 可以按 Tensor、层、head、token 或 block 保存。粒度越细越能跟随不同请求和位置的数值范围，但 metadata、统计和寻址成本也更高。Key 会参与注意力分数，Value 会参与加权求和，两者的误差传播不同，因此不能只用缓存字节数判断方案是否可用。

本章的 CPU/CUDA 连续与分页载荷保存浮点 K/V，Radix 前缀缓存共享同样的浮点块。缓存量化需要增加载荷数据类型、每块缩放因子元数据、写入事务、分页注意力后端和真实长上下文误差测试；块表、引用计数和终态释放继续沿用现有语义。

| 观察点 | 当前浮点 K/V | 量化 K/V 扩展 |
| --- | --- | --- |
| 写入 | 直接提交 K/V | 统计范围、量化并提交缩放因子与整数载荷 |
| 存储 | 浮点连续或分页块 | 低精度载荷加量化元数据 |
| Attention 读取 | 直接参与 QK 与 Value 聚合 | 反量化后计算或低精度融合 kernel |
| 验证 | 连续/分页结果一致 | 内存、长上下文 logits、token 与吞吐共同验证 |
| 教程入口 | CPU/CUDA 可运行实现 | 原理与扩展设计 |

## 框架对照与继续阅读

阅读框架源码时沿着三个问题追踪：谁分配物理块，谁保存真实 K/V，Attention 怎样获得地址信息。CPU 与 GPU 可以使用不同数据布局和执行内核，但都要维护相同的请求所有权和提交语义。

### 四个框架怎样管理缓存

以下按 2026-12-05 的官方设计与公开源码核对。分页是地址组织方式，前缀索引是复用方式，分层存储是容量扩展；它们可以组合，但不是同一个功能。

| 框架与来源 | 存储与复用怎样连接 | 本章应观察的区别 |
| --- | --- | --- |
| [vLLM 前缀缓存设计](https://docs.vllm.ai/en/latest/design/prefix_caching/) | 以块及其前缀身份组织复用，由 K/V 管理器分配请求块并维护引用 | 内容身份、块引用与 Attention 读地址分别由谁维护 |
| [SGLang Radix Cache](https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/mem_cache/radix_cache.py) | Radix 树匹配前缀，通过锁引用保护在用节点，并按策略淘汰可回收部分 | 树节点命中为何还要锁定；请求结束为何不等于删掉前缀 |
| [TensorRT-LLM K/V 系统](https://github.com/NVIDIA/TensorRT-LLM/blob/main/docs/source/features/kvcache.md) | 缓存管理器连接块分配、块复用、数据类型及不同 Attention 布局 | 缓存精度、物理布局与复用策略怎样独立配置再共同执行 |
| [DeepInfer BlockManager](https://github.com/deepseek-ai/DeepInfer/blob/main/csrc/engine/block_manager.hpp) | 块表连接序列与物理块，引用计数控制分配/归还，并区分暂时容量不足与永远无法容纳 | 不应把只有块引用管理的对象直接称为 Radix 前缀缓存 |

SGLang 的 [HiCache](https://docs.sglang.io/docs/advanced_features/hicache)继续讨论多级 K/V 存储。本教程当前验证请求私有载荷、分页事务与标准 GQA 前缀复用；跨层存储和跨节点传输需要额外的数据移动与失败验证。

| 教程对象 | 项目入口 | 重点追踪 |
| --- | --- | --- |
| 连续 K/V 与请求 Context | [llama.cpp](/reference/ecosystem/local_and_delivery#llama-cpp) | 单机 Context 怎样拥有并增长真实模型 K/V |
| `BlockTable`、`KvBlockPool` | [vLLM](/reference/ecosystem/production_frameworks#vllm) | Cache manager 怎样分配物理块并把地址元数据交给 Attention |
| 分页缓存最小骨架 | [nano-vLLM](/reference/ecosystem/teaching_projects#nano-vllm) | 页表、缓存分配和模型执行怎样传递状态 |
| `RadixPrefixCache` | [Mini-SGLang](/reference/ecosystem/teaching_projects#mini-sglang)、[SGLang](/reference/ecosystem/production_frameworks#sglang) | 前缀匹配、引用、释放、淘汰和缓存感知调度怎样协作 |
| CUDA 分页载荷与 Attention | [TensorRT-LLM](/reference/ecosystem/production_frameworks#tensorrt-llm) | 设备布局、K/V 数据类型和高性能 Attention kernel 怎样连接 |

Chapter08 接下来通过 `KvCacheTransaction` 预留和回收资源，K/V 数值继续由本章的数据面管理。
