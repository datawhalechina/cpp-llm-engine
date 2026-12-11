### Task3 · Decoder 结构与因果掩码

对应 [Chapter04](https://github.com/datawhalechina/cpp-llm-engine/blob/main/source/chapter04_attention/intro.md)。本周开始真正进入「一层 Decoder 在干什么」。

大概需要 **6–9 小时**。会算一点形状、写一个很小的程序；**不用**自己从零写完整 Attention。

---

### 你这周要搞懂什么

1. 输入进了一层 Decoder 之后，张量形状怎么变。  
2. 什么叫因果：前面的词不能看后面的词。  
3. 模型权重可以大家共用；每个请求的 K/V 历史不能共用。  
4. 仓库里 Decoder 层大概按什么顺序跑（能指到具体函数）。

一句话：**形状对、归属对、不能偷看未来。**

---

### 先读什么

必读（按顺序点开即可）：

1. [04.1 多头注意力](https://github.com/datawhalechina/cpp-llm-engine/blob/main/source/chapter04_attention/01_multihead_attention.md)
2. [04.2 层归一化与激活函数](https://github.com/datawhalechina/cpp-llm-engine/blob/main/source/chapter04_attention/02_layernorm_and_activation.md)
3. [04.3 前馈网络](https://github.com/datawhalechina/cpp-llm-engine/blob/main/source/chapter04_attention/03_feedforward.md)
4. [04.4 解码器层](https://github.com/datawhalechina/cpp-llm-engine/blob/main/source/chapter04_attention/04_decoder_layer.md)
5. [04.5 接入首层权重](https://github.com/datawhalechina/cpp-llm-engine/blob/main/source/chapter04_attention/05_load_first_layer.md)
6. [04.6 连接真实 TinyLlama 解码器](https://github.com/datawhalechina/cpp-llm-engine/blob/main/source/chapter04_attention/06_real_tinyllama_decoder.md)

先看一眼本章导读也行：[Chapter04 导读](https://github.com/datawhalechina/cpp-llm-engine/blob/main/source/chapter04_attention/intro.md)。

顺手翻一下源码结构（不用全懂）：仓库里的 `decoder_layer.cpp`、`attention_kernel.cpp`（可从 [Chapter04 代码目录](https://github.com/datawhalechina/cpp-llm-engine/tree/main/code/chapter04_attention) 进去找）。

MLA / FlashAttention / MoE，以及 [04.7 框架对照](https://github.com/datawhalechina/cpp-llm-engine/blob/main/source/chapter04_attention/07_framework_comparison.md) 先不用啃，有余力再看。

---

### 要交什么（四块，都要做）

#### 1）把仓库测试跑绿

在仓库根目录：

```bash
bash code/chapter04_attention/scripts/run.sh
```

再跑真实模型结构检查（模型路径换成你自己的 TinyLlama）：

```bash
CPP_LLM_ENGINE_MODEL_PATH="/你的路径/tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf" \
bash code/chapter04_attention/scripts/run_real_structure.sh
```

脚本说明也可对照：[Chapter04 代码 README](https://github.com/datawhalechina/cpp-llm-engine/blob/main/code/chapter04_attention/README.md)。

两段都过，截图留着。

#### 2）手算一题（写进学习记录）

假设：`batch=1`，序列长度 `4`，`d_model=8`，注意力头 `4`，KV 头 `2`（GQA）。

请写清楚：

1. 每个头的维度是多少？  
2. Q、K、V 拆成多头后，形状大概是怎样？（你约定一种写法，前后一致就行）  
3. 位置 `t=2` 的 query，允许看到哪些位置的 key？  
4. 用几行伪代码写出 Pre-Norm Decoder：两次残差分别加回谁。

#### 3）自己写一个「因果掩码」小程序（必做）

C++ 或 Python 都行。输入序列长度，输出一张掩码表：

- 未来位置（列号 > 行号）标成屏蔽（比如 `-inf`）  
- 其余是 `0`

要求：

- 打印 `seq_len=5` 的表  
- 至少 3 个自测：`[0][0]` 不屏蔽，`[0][1]` 要屏蔽，`[3][2]` 不屏蔽  
- 源码和运行结果贴进学习记录

#### 4）在仓库里找代码（必做）

回答下面三问，写清：**文件名 + 函数名**（不要只写「在 attention 里」）：

1. 第一次残差是加在哪一步后面？  
2. 因果（不能看未来）是在哪段逻辑里生效的？  
3. 「共享的模型权重」和「每个请求自己的 K/V」分别在哪些类型/对象里？

另外做个小观察（写 5～8 行就行）：如果两个请求共用同一份 K/V，会出什么问题？结合测试里「隔离」相关的意思谈谈。

---

### 学习记录请用这个模板

新建 `task3-learning-record.md`，打卡时整份贴上（或折叠代码块）：

```markdown
# Task3 学习记录
环境：系统 / 编译器 / git commit：
模型路径：

## 1. 测试
- run.sh：
- run_real_structure.sh：

## 2. 手算

## 3. 因果掩码
- 语言：
- 怎么运行：
- 输出：
- 自测：

## 4. 源码定位
1.
2.
3.

## 观察（K/V 为什么不能共用）

## 卡点（没有就写无）
```

---

### 打卡怎么交

**第一步：** 在本 Issue 下发 **一条评论**，包含：

- 上面的学习记录  
- 两段测试通过的截图  
- 因果掩码源码和输出  

**第二步：** 把这条评论截图发到微信群。群截图要能看清：**Issue 标题、你的 GitHub ID、微信群昵称**。

评论可直接套：

```text
微信群昵称：
环境：本地 NVIDIA / 云 GPU / 无 GPU / 国产卡 / Mac / 其他
系统：Linux / WSL2 / Windows / 其他
AI 占比 vs 人工占比：例如 70:30
学习记录：见下方 / 附件
测试截图：
当前卡点（如有）：
```

两项仓库测试都过，四块任务都写了，才算完成。跑挂了就在「卡点」里写报错，方便助教帮你看。
