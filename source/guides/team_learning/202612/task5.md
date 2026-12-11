### Task5 · 生成循环与分页 K/V

对应 [Chapter06](https://github.com/datawhalechina/cpp-llm-engine/blob/main/source/chapter06_generation/next/intro.md) + [Chapter07](https://github.com/datawhalechina/cpp-llm-engine/blob/main/source/chapter07_kv_cache/next/intro.md)。Decoder 会算了，这周把它接成「一个请求怎么把字一个个吐出来」，以及历史 K/V 怎么按页存。

这周内容最多，预计 **8–12 小时**。可以拆两天做：先生成，再分页。

---

### 你这周要搞懂什么

1. Prefill 和 Decode 谁先谁后，每一步吃几个词。  
2. 「已经发给用户的词」和「模型里已经写进 K/V 的长度」不是一回事，最后要对齐。  
3. 分页：逻辑位置怎么映射到「物理块 + 块里第几槽」。  
4. 预留了空间 ≠ 已经可以读；写到一半失败了要回滚。

一句话：**状态机对了，K/V 可见性也对了，分页才只是换种存法。**

---

### 先读什么

#### Chapter06（生成）

1. [06.1 请求契约](https://github.com/datawhalechina/cpp-llm-engine/blob/main/source/chapter06_generation/next/01_request_contract.md)
2. [06.2 Prefill 与 Decode](https://github.com/datawhalechina/cpp-llm-engine/blob/main/source/chapter06_generation/next/02_prefill_decode.md)
3. [06.3 单请求生成循环](https://github.com/datawhalechina/cpp-llm-engine/blob/main/source/chapter06_generation/next/03_single_request_loop.md)
4. [06.4 请求生命周期](https://github.com/datawhalechina/cpp-llm-engine/blob/main/source/chapter06_generation/next/04_request_lifecycle.md)
5. [06.5 采样与停止](https://github.com/datawhalechina/cpp-llm-engine/blob/main/source/chapter06_generation/next/05_sampling_stop.md)
6. [06.6 词元历史与模型 K/V](https://github.com/datawhalechina/cpp-llm-engine/blob/main/source/chapter06_generation/next/06_single_request_kv_semantics.md)
7. [06.7 流式输出与错误](https://github.com/datawhalechina/cpp-llm-engine/blob/main/source/chapter06_generation/next/07_streaming_errors.md)
8. [06.8 真实单请求生成](https://github.com/datawhalechina/cpp-llm-engine/blob/main/source/chapter06_generation/next/08_real_tinyllama_generation.md)

导读：[Chapter06 导读](https://github.com/datawhalechina/cpp-llm-engine/blob/main/source/chapter06_generation/next/intro.md)

#### Chapter07（分页 K/V）

1. [07.1 K/V 基线](https://github.com/datawhalechina/cpp-llm-engine/blob/main/source/chapter07_kv_cache/next/01_kv_baseline.md)
2. [07.2 块表与映射](https://github.com/datawhalechina/cpp-llm-engine/blob/main/source/chapter07_kv_cache/next/02_block_mapping.md)
3. [07.3 分页事务](https://github.com/datawhalechina/cpp-llm-engine/blob/main/source/chapter07_kv_cache/next/03_paged_transaction.md)
4. [07.4 分页 Attention](https://github.com/datawhalechina/cpp-llm-engine/blob/main/source/chapter07_kv_cache/next/04_paged_attention.md)
5. [07.5 真实模型迁移](https://github.com/datawhalechina/cpp-llm-engine/blob/main/source/chapter07_kv_cache/next/05_real_model_migration.md)

导读：[Chapter07 导读](https://github.com/datawhalechina/cpp-llm-engine/blob/main/source/chapter07_kv_cache/next/intro.md)

源码可从这些目录找：

- [Chapter06 代码](https://github.com/datawhalechina/cpp-llm-engine/tree/main/code/chapter06_generation)
- [Chapter07 代码](https://github.com/datawhalechina/cpp-llm-engine/tree/main/code/chapter07_kv_cache)

常见文件名：生成循环（runtime 一类）、`block_table`、`paged_kv_cache`（以仓库实际文件名为准）。

有余力再看：[07.6 生产扩展](https://github.com/datawhalechina/cpp-llm-engine/blob/main/source/chapter07_kv_cache/next/06_production_extensions.md)、[06.9 框架对照](https://github.com/datawhalechina/cpp-llm-engine/blob/main/source/chapter06_generation/next/09_framework_comparison.md)。

---

### 要交什么（都要做）

#### 1）把仓库测试跑绿

```bash
bash code/chapter06_generation/scripts/run_generation_core.sh
bash code/chapter07_kv_cache/scripts/run.sh
```

```bash
export CPP_LLM_ENGINE_MODEL_PATH="/你的路径/tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf"
bash code/chapter06_generation/scripts/run_real_generation.sh
bash code/chapter07_kv_cache/scripts/run_real_paged_kv.sh
```

四条都过，截图留着。

#### 2）画一张生成过程表（手算）

设定：提示词 5 个词，最多生成 3 个词；假设第 2 个生成词就是 EOS，于是提前停。

按「每一步一行」列表，至少包含：

- 这一步是 Prefill 还是 Decode  
- 这一步吃几个输入词  
- 要不要采样  
- 采完要不要停  
- 目前已经生成了几个词  
- 模型侧 K/V 有效长度大概是多少  

再答：

1. 如果一直不遇到 EOS，Decode 最多几次？  
2. 中途有没有可能「用户已经看到的词」和「K/V 长度」暂时对不齐？什么情况下会？

#### 3）自己写块表小程序（必做）

实现一个很简单的块表：

- 有 `block_size`  
- 有物理块 id 列表  
- 给逻辑位置 `pos`，返回 `(物理块 id, 块内槽位)`  
- 越界要能报错  

必过例子（`block_size=4`，块列表 `[5,2]`）：

- `0 → (5,0)`，`3 → (5,3)`，`4 → (2,0)`，`6 → (2,2)`  
- `8` 应该失败  
- 再追加物理块 `9` 之后，`8 → (9,0)` 要成功  

源码和测试输出贴进学习记录。

有余力再加：模拟 `reserve / commit / rollback`（预留、提交、回滚）三个状态。

#### 4）找代码 + 写故障怎么处理（必做）

源码定位（文件名 + 函数名）：

1. 第一个生成出来的词，是在哪提交进请求结果的？  
2. 分页写入失败时，回滚大概动了哪些东西？  
3. 真实分页测试里，哪一点在表达「和连续存储算出来的结果一致」？

故障题（自己写清楚处置办法）：

> Prefill 才写完一半层的 K/V 就失败了。

请写：下一拍 Attention 能不能读这些半成品？哪些要回滚？请求算失败还是允许重试？为什么？

最后从真实脚本输出里摘 2 条你看到的通过信息（隔离、回滚、一致等），写进学习记录。

---

### 学习记录模板

```markdown
# Task5 学习记录
环境 / commit / 模型路径：

## 1. 测试（四条）

## 2. 生成过程表 + 两问

## 3. 块表源码与测试

## 4. 源码定位

## 5. 故障怎么处理

## 6. 真实输出里摘到的证据

## 卡点
```

---

### 打卡怎么交

本 Issue **一条评论**：学习记录 + 四段测试截图 + 块表源码输出。  
再截图发微信群（Issue 标题、GitHub ID、群昵称要清晰）。

```text
微信群昵称：
环境：本地 NVIDIA / 云 GPU / 无 GPU / 国产卡 / Mac / 其他
系统：Linux / WSL2 / Windows / 其他
AI 占比 vs 人工占比：例如 70:30
学习记录：
测试截图：
当前卡点（如有）：
```

四条测试都过，上面几块都写了，才算完成。这周紧的话，先保证测试和块表，故障题也请尽量写完整。
