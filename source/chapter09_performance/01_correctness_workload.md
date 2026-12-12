# 09.1 先固定正确结果和负载

性能数字只有在输出正确、输入条件相同的前提下才有意义。本章把正确性检查放在计时结果之前：任一 golden、上下文、缓存事务或输出长度检查失败，本次记录只能用于排错，不能进入 A/B 比较。

余弦相似度、最大绝对误差和均方根误差的统一定义见 [`F-EVAL-01`](../reference/formulas.md#f-eval-01) 和 [`F-EVAL-02`](../reference/formulas.md#f-eval-02)。

## 测量在请求处理中的位置

调度器和服务层产生实际执行结果，性能实验记录并分析这些结果：

| 章节 | 处理什么 | 主要产物 |
| --- | --- | --- |
| Chapter08 | 选择本步请求、组织模型批调用与缓存提交 | 调度计划、批执行结果与资源变化 |
| Chapter09 | 固定负载，采集样本，统计指标并比较实现 | 原始样本、热点分析与 A/B 结论 |
| Chapter10 | 接收请求、管理连接与终态、返回输出 | HTTP/SSE 响应、请求计数与阶段耗时 |

阶段耗时、函数或计算核剖析用于找原因；端到端 A/B 用于判断改动是否改善完整请求。两者使用相同的模型与输入条件，计时范围分别写清。

## 正确性闸门检查什么

| 检查项 | 典型证据 | 失败后的处理 |
| --- | --- | --- |
| 输出 | 固定词元、logits 容差或参考输出 | 标记 `correctness_pass=false` |
| 状态 | position、token history 和 K/V 长度一致 | 停止统计性能结论 |
| 资源 | reserve/commit/rollback 后无泄漏 | 先修复生命周期错误 |
| 批量语义 | 顺序执行与批量执行逐请求一致 | 不比较批量吞吐 |

数值相似与生成一致是不同检查项。真实 Decoder 若出现“logits 数值通过、自由序列不一致”，应先用同历史逐步对照定位首次排序变化；它仍属于正确性诊断，不能仅凭 Top-5 重合将 `correctness_pass` 改为成功。诊断思路见 [Chapter04 数值验收](../chapter04_attention/05_real_model_integration.md#数值通过但首个词元不同怎样定位)。

## 先确认哪一层证据失败

测试从局部对象逐步扩大到真实模型和性能实验。每一层都回答不同问题：端到端输出验证主路径，局部测试验证失败回滚，重复性能实验检查历史行为和性能变化。

| 层级 | 检查对象 | 典型证据 |
| --- | --- | --- |
| 对象与不变量 | 单个函数、状态转换、容量与所有权 | 单元测试、接口与不变量测试 |
| 组件协作 | Runtime、Cache、Scheduler 的提交与回滚 | 组件和跨章集成测试 |
| 教学主线 | Chapter00–10、引擎集成与多模态默认路径 | `npm run test:regression` |
| 发布验收 | Release 构建中的关键 owner、label 和 target | `npm run test:release-contracts` |
| 真实模型 | GGUF、词元、logits、HTTP/SSE | TinyLlama CPU/CUDA、Qwen3 稠密架构、Qwen1.5-MoE 与 DeepSeek-V2-Lite golden |
| 性能实验 | 固定模型、负载、环境和重复样本 | Chapter09 evidence 与 A/B 决策 |

## 负载固定什么

`workload_id` 代表一组可重复的输入条件，不是随意填写的实验名称。改变模型、提示集合、输入/输出长度、请求数或到达方式时，应使用新的负载身份。实验名称回答“这次运行是什么”，负载身份回答“执行了什么”；量化、后端和调度策略等待验证因素写入实验身份与检查项。<a href="https://github.com/datawhalechina/cpp-llm-engine/blob/main/code/chapter09_performance/include/chapter09_performance/evidence_record.h"><code>EvidenceRecord</code></a> 同时保存 `workload` 字段、环境和正确性检查，比较器会逐项核对，而不是只相信相同的 `workload_id`。

| 条件 | 为什么会改变结果 |
| --- | --- |
| 模型与量化 | 权重大小、算术强度和 Kernel 路径不同 |
| Prompt 与输出长度 | Prefill/Decode 占比和 K/V 容量不同 |
| 请求数与到达模式 | 排队、批量机会和尾延迟不同 |
| 后端与线程配置 | 指令集、并行度和内存访问路径不同 |
| 调度与缓存策略 | 每步有效词元数和资源等待不同 |

用于 A/B 的实现开关不应混入负载身份。比如 `scalar/AVX2` 和 `sequential/parallel` 描述“怎样执行”，应写入实验身份和检查项；请求数、prompt、输出长度与到达方式描述“执行什么”，才属于负载。这样同一负载下的两种实现仍然可以作为一组实验，但实验记录必须明确指出改变了哪个因素。

## 验证正确性闸门

从仓库根目录运行：

```bash
bash code/chapter09_performance/scripts/run.sh
```

`chapter09_evidence_contract_test` 会接受完整记录，并拒绝正确性失败、样本数不等于测量轮数或不完整的变长 prompt。通过后再进入 `09.2`，把相同记录格式和校验规则放进预热与重复测量流程。
