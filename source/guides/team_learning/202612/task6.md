### Task6 · 调度与连续批处理

对应 [Chapter08](https://github.com/datawhalechina/cpp-llm-engine/blob/main/source/chapter08_scheduling/next/intro.md)。Task5 是「一个请求怎么跑完」；这周是「好几个请求一起抢资源时，下一步到底跑谁」。

预计 **7–10 小时**。要推演、写一个很小的调度器；**不用**上 CUDA，也 **不用** 搭 HTTP 服务。

---

### 你这周要搞懂什么

1. 每一步能跑多少请求、能吃多少词，是有上限的。  
2. 长提示可以切成几段 Prefill；中间段一般先不采样。  
3. 把请求丢进一个列表，再 for 循环一个个跑，**通常不算**真正的 Tensor Batch。  
4. 计划做好了但显存/块不够，或者跑到一半失败：该延后、该回滚，不能硬撑着出脏结果。

一句话：**调度产出的是能执行、也能撤回的计划；Batch 要看算子是不是一次算多家。**

---

### 先读什么

必读（按顺序点开即可）：

1. [08.1 调度规则与基线](https://github.com/datawhalechina/cpp-llm-engine/blob/main/source/chapter08_scheduling/next/01_scheduler_baseline.md)
2. [08.2 单步计划与连续批处理](https://github.com/datawhalechina/cpp-llm-engine/blob/main/source/chapter08_scheduling/next/02_step_batching.md)
3. [08.3 分块 Prefill 与优先级](https://github.com/datawhalechina/cpp-llm-engine/blob/main/source/chapter08_scheduling/next/03_chunked_priority.md)
4. [08.4 真实解码批次 / Tensor Batch](https://github.com/datawhalechina/cpp-llm-engine/blob/main/source/chapter08_scheduling/next/04_tensor_batch.md)

导读：[Chapter08 导读](https://github.com/datawhalechina/cpp-llm-engine/blob/main/source/chapter08_scheduling/next/intro.md)

源码重点看调度相关与真实 batch 测试入口，可从 [Chapter08 代码目录](https://github.com/datawhalechina/cpp-llm-engine/tree/main/code/chapter08_scheduling) 进入（如 `scheduler.cpp`，以仓库实际文件名为准）。脚本说明见 [Chapter08 代码 README](https://github.com/datawhalechina/cpp-llm-engine/blob/main/code/chapter08_scheduling/README.md)。

有余力再看：

- [08.5 重叠调度](https://github.com/datawhalechina/cpp-llm-engine/blob/main/source/chapter08_scheduling/next/05_overlap_scheduling.md)
- [08.6 框架对照](https://github.com/datawhalechina/cpp-llm-engine/blob/main/source/chapter08_scheduling/next/06_framework_comparison.md)

整体路线也可对照：[CPU 六任务学习计划](https://github.com/datawhalechina/cpp-llm-engine/blob/main/source/guides/cpu_learning_plan.md)。

---

### 要交什么（都要做）

#### 1）把仓库测试跑绿

```bash
bash code/chapter08_scheduling/scripts/run.sh
```

```bash
CPP_LLM_ENGINE_MODEL_PATH="/你的路径/tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf" \
bash code/chapter08_scheduling/scripts/run_real_batch.sh
```

两段都过，截图留着。

#### 2）三道推演题（手算）

公共设定：

- 每步最多 2 个请求  
- 每步总词元预算 4  
- Prefill 可以切块，单段最多 3  
- Decode 每次消耗预算 1  
- Prefill 还没吃完时，不要采样首个输出  
- 除特别说明外，缓存够用  

**题 A**  
A 要做 Decode（1 个词）；B 还剩 6 个 prompt 词没 Prefill。  
问：这一步怎么排？B 能不能采样？排完后 B 还剩多少 Prefill？

**题 B**  
A Prefill 剩 2；B Prefill 剩 2；C Decode 1。每步最多 2 个请求。  
问：为什么不能三个都进？如果策略是「Decode 优先」，这一步应怎么排？

**题 C**  
计划本来是 A Decode + B Prefill(3)，预留块的时候发现只够 A。  
问：要不要硬跑原计划？可以只跑 A、B 延后吗？如果已经预留了但模型跑失败，请求状态、缓存、输出分别怎么办？

#### 3）自己写一个迷你调度器（必做）

逻辑题，接不接真模型都行。规则请实现成代码：

1. 每步请求数不超过上限  
2. 总词数不超过预算  
3. Prefill 本步词数 = `min(剩余 Prefill, 单段上限, 剩余预算)`  
4. Decode 本步固定 1 词（预算不够就别选它）  
5. 挑选顺序：**先 Decode，再 Prefill**；同类型按 id 从小到大  
6. 给出本步计划后，能更新 Prefill 剩余量  

必过用例：

```text
预算=4，每步最多2个请求，单段上限=3
请求：
  id=1 DECODE
  id=2 PREFILL 剩余6
期望计划：[(1, DECODE, 1), (2, PREFILL, 3)]
执行后：id2 剩余 Prefill = 3
```

再自己加至少 2 个自测（例如预算很紧、两个 Prefill 抢名额），写清你的期望。

有余力：给等待步数加一点「老化加分」，证明等太久的请求能插队。

#### 4）找代码 + 写一段短文（必做）

源码定位：

1. 「生成本步计划」的主入口函数/方法叫什么？  
2. 容量不够时，代码是丢掉请求、缩小 chunk，还是整步重来？（按你看到的路径写）  
3. 真实 batch 测试怎么体现「多个请求没有把 K/V 搞串」？

短文 300～500 字：

> 把 N 个请求放进列表，再 for 循环调用单请求 forward，为什么通常不算真正的 Tensor Batch？  
> 真要成 Batch，至少哪一层要共享计算？各请求的 K/V 又该怎么读？

请尽量用本章的说法（单步计划 / 执行 / 张量批次等），别空喊「并行」。

最后根据真实 batch 测试输出，记一下：大概几个请求、你看到的通过信息至少 2 条。

---

### 学习记录模板

```markdown
# Task6 学习记录
环境 / commit / 模型路径：

## 1. 测试

## 2. 题 A / B / C

## 3. 迷你调度器
- 怎么运行：
- 必过用例输出：
- 另外两个自测：

## 4. 源码定位

## 5. 真假 Batch 短文

## 6. 真实 batch 摘录

## 卡点
```

---

### 打卡怎么交

本 Issue **一条评论**：学习记录 + 测试截图 + 调度器源码输出。  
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

两项测试都过，推演、小调度器、短文都交了，才算完成。
