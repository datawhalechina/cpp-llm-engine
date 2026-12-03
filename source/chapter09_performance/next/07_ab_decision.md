# 09.7 用单变量 A/B 形成优化决策

本节的 A/B 实验指基线/候选对照，与章节学习阶段无关。实验只改变一个待验证因素。baseline 与 experiment 必须通过相同正确性闸门，并使用相同负载、模型、后端、构建类型、编译器和硬件身份。

当前比较器还要求两侧使用相同的预热次数和测量次数。策略必须在实验前选择延迟或吞吐作为主指标；主指标没有改善时，即使保护指标没有越界，也不会输出 `KEEP`。真实服务入口默认预热 1 轮、测量 3 轮。

## 实验步骤

| 步骤 | 操作 | 产物 |
| --- | --- | --- |
| 1 | 写出优化假设和主指标 | 实验说明 |
| 2 | 运行 baseline 并保存原始样本 | baseline 测量记录 |
| 3 | 只改变一个实现或参数 | 可审查的差异 |
| 4 | 运行 experiment 并保存原始样本 | experiment 测量记录 |
| 5 | 检查可比性和正确性 | 比较资格 |
| 6 | 计算变化并应用策略 | 独立对比记录 |

## 常见的无效比较

对比器应先返回 `NOT_COMPARABLE` 或正确性失败，再计算性能差异。不能用零值或默认值伪造一个可比较结论。

| 情况 | 为什么无效 |
| --- | --- |
| 同时改变算法、线程数和编译选项 | 无法判断哪个变化产生效果 |
| baseline 冷启动、experiment 已预热 | 缓存状态不同 |
| 只保留最快的一次 | 选择偏差掩盖波动 |
| 输出错误但速度更快 | 计算任务已经改变 |
| 不同输入长度共用负载 ID | Prefill/Decode 比例不可比 |

## 用配对顺序和矩阵检查结论

同一进程中先运行哪条路径，可能改变缓存、温度和设备时钟。教程的 CUDA 自适应 GEMV 与 CPU MoE 实验分别采用 `baseline-first` 和 `experiment-first` 两轮顺序，把同一负载下的样本配对保存。两轮方向不一致时，结论应标记为证据不足，而不是挑选有利的一轮。

单点 A/B 只回答一个负载。候选实现通过后，再改变 batch、上下文长度或 Decode 步数形成适用范围矩阵；每个单元仍执行正确性检查和反向顺序。矩阵中的控制组若也出现大幅波动，应先检查环境和测量流程，再解释实现差异。

## 验证比较器

<a href="https://github.com/datawhalechina/cpp-llm-engine/blob/main/code/chapter09_performance/src/comparison.cpp"><code>compare()</code></a> 先检查正确性、环境、负载、预热和测量轮数，再计算主指标与保护指标。执行：

```bash
bash code/chapter09_performance/scripts/run.sh
```

`chapter09_comparison_test` 应覆盖 `KEEP`、`REJECT`、`NOT_COMPARABLE` 和 `INVALID`，并证明主指标未改善时不会输出 `KEEP`。有真实模型时，`bash code/chapter09_performance/scripts/run_real_evidence.sh ab` 还会生成 `real-service-ab-decision.json`，其中保存 baseline、experiment、负载、阈值、变化和结论。

## 把比较结果变成后续动作

性能决策由正确性、可比性和阈值共同决定。吞吐提升不自动覆盖延迟、内存或公平性回退；主指标和保护指标需要在实验前写清楚。

| 决策 | 条件 | 后续动作 |
| --- | --- | --- |
| `KEEP` | 正确、可比，主指标改善且保护指标未越界 | 保留修改并登记证据 |
| `REJECT` | 正确、可比，但主指标未改善或保护指标越界 | 回退、重新设计或保留为显式实验路径 |
| `NOT_COMPARABLE` | 负载或关键环境不一致 | 修正实验后重跑 |
| `INVALID` | 任一侧正确性或记录校验失败 | 先修复功能问题 |

## 性能回归检查

持续集成运行短小、稳定的功能与记录格式检查。真实性能容易受到共享机器影响，因此 CI 计时用于发现明显异常；发布结论来自专用机器上的重复实验。

| 层级 | 自动化内容 | 结论强度 |
| --- | --- | --- |
| 每次提交 | 正确性、记录 schema、统计与比较器测试 | 数据链路没有破坏 |
| 定期运行 | 固定机器、固定负载、多轮样本 | 发现趋势与明显回退 |
| 发布实验 | 环境快照、完整样本、阶段剖析、A/B 记录 | 支持优化保留决策 |

实验资产登记表保存结论和结果路径，正文解释方法。当前 AVX2 顺序/并行请求决策见 <a href="https://github.com/datawhalechina/cpp-llm-engine/blob/main/code/chapter09_performance/results/evidence/tinyllama_service_core_cpu-avx2-dispatch-decision.json"><code>dispatch-decision.json</code></a>；文件引用两份 evidence，不复制原始样本。

局部计算核或专家子层通过检查后，还要沿真实解码器、生成运行时、调度器和服务逐层复核。每一层重新固定计时范围和保护指标；端到端证据决定默认执行路径，适用范围矩阵说明该决定覆盖哪些批大小、上下文和解码步数。

## 验证决策回归

运行 `bash code/chapter09_performance/scripts/run.sh`。`chapter09_comparison_test` 应锁定四类决策，`chapter09_versioned_evidence_test` 应确认已归档结果仍符合当前 schema，`chapter09_real_evidence_bridge_test` 应确认真实服务样本可以进入同一比较器。

决策文件回答指定负载下是否保留修改。服务延迟的起点、排队与网络范围由 Chapter10 固定；下一篇将本章证据对象映射到生产框架的工具链。
