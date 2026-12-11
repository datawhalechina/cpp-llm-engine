### Task4 · 量化误差与数值对照

对应 [Chapter05](https://github.com/datawhalechina/cpp-llm-engine/blob/main/source/chapter05_quantization/intro.md)。Task3 搞清了 Decoder 长什么样，这周回答：权重存成整数之后，怎么还能算对？

大概 **7–10 小时**。要手算、写一个小量化程序；**不用**自己写 Q4_K 解包内核。

---

### 你这周要搞懂什么

1. 量化时，误差从哪来（舍入、把大数裁掉等）。  
2. 「先全部还原成浮点再乘」和「边还原边乘」差在哪，后者省了什么。  
3. 为什么「最后生成的词一样」还不够证明实现正确。  
4. 真实 TinyLlama 的多层对照测试，到底在检查哪些东西。

一句话：**要对，就拿出分层证据，别只盯最后一个词。**

---

### 先读什么

必读（按顺序点开即可）：

1. [05.1 量化基础](https://github.com/datawhalechina/cpp-llm-engine/blob/main/source/chapter05_quantization/01_quantization_basics.md)
2. [05.4 反量化算子](https://github.com/datawhalechina/cpp-llm-engine/blob/main/source/chapter05_quantization/04_dequantize_op.md)
3. [05.5 量化线性层](https://github.com/datawhalechina/cpp-llm-engine/blob/main/source/chapter05_quantization/05_linear_with_quant.md)
4. [05.6 精度验证](https://github.com/datawhalechina/cpp-llm-engine/blob/main/source/chapter05_quantization/06_accuracy_validation.md)

可选导读：[Chapter05 导读](https://github.com/datawhalechina/cpp-llm-engine/blob/main/source/chapter05_quantization/intro.md)。

源码不用改，但要能找到入口：反量化 / 量化 Linear 相关文件（可从 [Chapter05 代码目录](https://github.com/datawhalechina/cpp-llm-engine/tree/main/code/chapter05_quantization) 找，常见如 `dequantize_op.cpp`、`q4k_kernel.cpp`，以仓库实际文件名为准）。

有余力再看：

- [05.2 扩展张量](https://github.com/datawhalechina/cpp-llm-engine/blob/main/source/chapter05_quantization/02_extend_tensor.md)
- [05.3 加载量化权重](https://github.com/datawhalechina/cpp-llm-engine/blob/main/source/chapter05_quantization/03_load_quantized_weights.md)

---

### 要交什么（四块，都要做）

#### 1）把仓库测试跑绿

```bash
bash code/chapter05_quantization/scripts/run.sh
```

```bash
CPP_LLM_ENGINE_MODEL_PATH="/你的路径/tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf" \
bash code/chapter05_quantization/scripts/run_real_decoder.sh
```

如果 llama.cpp 不在默认位置，按脚本说明设置 `LLAMA_CPP_ROOT`、`LLAMA_CPP_BUILD_DIR`。也可对照：[Chapter05 代码 README](https://github.com/datawhalechina/cpp-llm-engine/blob/main/code/chapter05_quantization/README.md)。

两段都过，截图留着。

#### 2）手算（写进学习记录）

公式：`q = clamp(round(x / scale), -127, 127)`，还原：`x̂ = q * scale`，`scale=0.1`。

把下面填完：

| x | q | 还原值 x̂ | 绝对误差 | 你觉得误差主要因为啥 |
| --- | --- | --- | --- | --- |
| 0.26 | | | | |
| -0.24 | | | | |
| 20.0 | | | | |
| -20.0 | | | | |

再答两句：

1. 如果去掉 clamp，`x=20` 会发生什么？  
2. 为什么「一段一段各自设 scale」通常比「整张矩阵一个 scale」更靠谱？

#### 3）自己写 INT8 往返小程序（必做）

自己造一个长度至少 32 的浮点向量（有正有负，最好有大一点的数）。

要做：

1. 用 `scale = max(|W|) / 127` 整段量化再还原，算出最大绝对误差和 RMSE。  
2. 再把向量切成 4 段，每段各自 scale，再比一次 RMSE。  
3. 学习记录里写：哪种误差更小？结合你的数据分布说原因。  
4. 至少两个自测：全 0；只有一个很大的数。

这题请自己按公式写，不要直接调用仓库里的量化接口交差。

#### 4）找代码 + 填证据表（必做）

源码定位（写文件名 + 函数/类名）：

1. 「先反量化再算」和「边解码边乘」大概分别从哪进？  
2. 边算那种，中间通常不会完整存下来的是什么？  
3. 精度相关测试里，除了最终词，还看了什么？（至少写 2 类）

然后根据你跑 `run_real_decoder.sh` 的实际输出/测试名，填至少 3 行：

| 证据类型 | 你看到的具体项 | 它能说明什么 | 它还说明不了什么 |
| --- | --- | --- | --- |
| （自己填） | | | |

---

### 学习记录模板

```markdown
# Task4 学习记录
环境 / commit / 模型路径：

## 1. 测试

## 2. 手算表 + 两问

## 3. INT8 往返
- 怎么运行：
- 整段 RMSE / max err：
- 分 4 段 RMSE：
- 结论：

## 4. 源码定位

## 5. 证据表

## 卡点
```

---

### 打卡怎么交

在本 Issue 下发 **一条评论**：学习记录 + 测试截图 + 小程序源码和输出。  
再把评论截图发微信群（要能看清 Issue 标题、GitHub ID、群昵称）。

```text
微信群昵称：
环境：本地 NVIDIA / 云 GPU / 无 GPU / 国产卡 / Mac / 其他
系统：Linux / WSL2 / Windows / 其他
AI 占比 vs 人工占比：例如 70:30
学习记录：
测试截图：
当前卡点（如有）：
```

两项测试都过，四块都写了，才算完成。
