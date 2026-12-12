# 07.0 管理分页 K/V 与物理内存

本章从连续 K/V 缓存出发，把词元位置映射到固定大小的物理块，学习分页读写、写入提交、失败回滚和资源释放，再用前缀索引让多个请求复用已有计算。

![逻辑词元经过块表访问分页 K/V](../assets/diagrams/chapter07-kv-cache.svg)

连续与分页描述数据布局，标准 K/V 与 MLA 描述缓存内容，前缀复用则建立在物理块共享之上。正文分别解释这些关系及其实现方式。

## 正文目录

| 页面 | 核心问题 |
| --- | --- |
| [07.1 K/V 形状与连续缓存](./01_kv_baseline.md) | 历史键值保存什么，缓存系统怎样分层 |
| [07.2 块表与物理内存](./02_block_mapping.md) | 逻辑词元怎样找到物理块与槽位 |
| [07.3 分页 K/V 事务](./03_paged_transaction.md) | 怎样预留、写入、提交和回滚标准 K/V 与 MLA |
| [07.4 分页注意力](./04_paged_attention.md) | 注意力怎样读取分散的物理块 |
| [07.5 真实模型迁移](./05_real_model_migration.md) | 真实解码器怎样从连续缓存接入分页存储 |
| [07.6 前缀复用与扩展](./06_production_extensions.md) | 怎样共享前缀、管理引用，并理解低精度缓存 |

代码结构、源码索引与运行入口见[本章代码说明](https://github.com/datawhalechina/cpp-llm-engine/blob/main/code/chapter07_kv_cache/README.md)。
