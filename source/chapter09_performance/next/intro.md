# 09.0 用证据判断性能变化

## 本章导读

前八章已经提供模型执行、缓存和调度路径。本章先固定输入、输出和运行环境，再测量延迟、吞吐与内存；发现变化后，用性能剖析缩小范围，最后通过单变量基线/候选对照（A/B 实验）决定保留或回退修改。Chapter09 不进入运行时调用链：Chapter08 和 Chapter10 产生样本，本章定义怎样记录、比较和解释这些样本。

| 章节 | 运行时角色 | 主要产物 | 核心验证 |
| --- | --- | --- | --- |
| Chapter08 | 在一个模型步内选择请求并组织批量执行 | `StepBatchPlan`、优先级策略、批执行器交接 | 候选顺序、缓存事务、批量结果 |
| Chapter09 | 对执行和服务结果建立可复查证据 | 负载、样本、统计、A/B 决定 | 记录完整、实验可比、结论可回归 |
| Chapter10 | 管理请求进入、连接、终态和资源释放 | `ServiceCore`、HTTP/SSE、指标 | 准入、取消、写回、释放和真实服务 |

| 学习线 | 本章怎样学习 | 可验证产物 |
| --- | --- | --- |
| 固定负载与测量 | 从正确性闸门进入固定负载，记录样本并聚合指标 | 可复现的测量记录 |
| 性能剖析 | 从阶段耗时进入函数与计算核，定位主要成本 | 与同一负载对应的热点及原因指标 |
| 优化决策 | 只改变一个因素，比较基线与候选实现 | 可比较的实验记录与四态决策 |
| G GPU 坐标 | 沿用证据身份，分别记录 Nsight 热点和真实端到端 A/B | 融合量化 GEMV 剖析、Attention 预填充/解码样本与默认路径决策 |
| M 多模态坐标 | 固定图片、预处理和文本输入后，分开记录视觉阶段与语言阶段 | CPU 动态图片服务基准；CUDA 图文生成、服务与双请求解码组批正确性证据 |

| 本章新术语 | 先这样理解 | 首次解释 |
| --- | --- | --- |
| 负载（workload） | 一组固定的模型、输入、输出长度和并发条件 | [`09.1 正确性与负载`](./01_correctness_workload.md) |
| 墙钟时间（wall-clock time） | 从入口到结果可用按真实时钟经过的时间 | [`09.3 指标`](./03_metrics.md) |
| 首词元延迟（TTFT） | 从请求进入到第一个输出词元可用的时间 | [`09.3 指标`](./03_metrics.md) |
| 词元间延迟（ITL） | 流式生成中相邻输出词元之间的时间 | [`09.3 指标`](./03_metrics.md) |
| 性能剖析（Profiling） | 把总耗时拆到阶段、函数或计算核 | [`09.4 工具顺序`](./04_profiling_tools.md) |

![Chapter 09 主图：从正确性闸门到性能决策](../../assets/diagrams/chapter09-performance.svg)

Chapter09 从请求调用链之外观察各阶段；它与运行对象的关系见 [Chapter06–10 跨章协作图](../../chapter06_generation/next/intro.md#跨章协作)。

## 开始学习

先确认输出正确，再学习怎样固定负载、保留逐轮样本和判断两次实验是否可比。性能剖析解释时间花在哪里，基线/候选对照决定是否保留修改，两类证据共同支持结论。这里的 A/B 只表示两种待比较实现，与教学基线到真实模型的学习阶段无关。

| 顺序 | 路线 | 页面 | 先看源码 | 读完后应得到什么 |
| --- | --- | --- | --- | --- |
| 1 | 负载与测量 | [`09.1 正确性与负载`](./01_correctness_workload.md)、[`09.2 实验入口`](./02_benchmark_setup.md) | <a href="https://github.com/datawhalechina/cpp-llm-engine/blob/main/code/chapter09_performance/src/evidence_record.cpp"><code>evidence_record.cpp</code></a> | 哪些条件必须固定，错误结果为何不能进入性能比较 |
| 2 | 负载与测量 | [`09.3 指标与统计`](./03_metrics.md) | <a href="https://github.com/datawhalechina/cpp-llm-engine/blob/main/code/chapter09_performance/src/statistics.cpp"><code>statistics.cpp</code></a> | 原始样本怎样变成可复查的聚合结果 |
| 3 | 剖析与决策 | [`09.4 剖析工具`](./04_profiling_tools.md)、[`09.5 热点归因`](./05_hotspot_attribution.md) | <a href="https://github.com/datawhalechina/cpp-llm-engine/blob/main/code/engine/scripts/run_real_decoder_profile.sh"><code>run_real_decoder_profile.sh</code></a> | 应该先看总量、阶段、函数还是计算核 |
| 4 | 剖析与决策 | [`09.6 流水线优化`](./06_pipeline_optimization.md)、[`09.7 A/B 与决策`](./07_ab_decision.md) | <a href="https://github.com/datawhalechina/cpp-llm-engine/blob/main/code/chapter09_performance/src/comparison.cpp"><code>comparison.cpp</code></a> | 如何减少阶段等待，并形成保留、回退或重测结论 |
| 5 | 扩展 | [`09.8 框架对照`](./08_framework_comparison.md) | [代码实验入口](https://github.com/datawhalechina/cpp-llm-engine/blob/main/code/chapter09_performance/README.md#选择实验入口)、[实验资产](../../reference/experiment_assets.md) | 怎样把相同方法用于 CPU、CUDA、MoE 和多模态实验 |

## 验证与下一步

| 验收层级 | 执行入口 | 通过条件 | 适用阶段 |
| --- | --- | --- | --- |
| L1 证据结构 | `bash code/chapter09_performance/scripts/run.sh` | 记录校验、统计聚合、不可比输入和回退策略测试通过 | 学完本章必做 |
| L2 真实模型 | `bash code/chapter09_performance/scripts/run_real_evidence.sh service` | TinyLlama 原始样本进入统一证据，正确性闸门通过 | 本地有模型时执行 |
| L3 单变量决策 | `bash code/chapter09_performance/scripts/run_real_evidence.sh ab` | 两条路径保存独立原始样本，并输出可追溯的决策文件 | 修改默认实现前执行 |
| L4 专项扩展 | 按问题从[代码实验入口](https://github.com/datawhalechina/cpp-llm-engine/blob/main/code/chapter09_performance/README.md#选择实验入口)选择脚本 | 模型、负载和正确性一致，局部原因与端到端结论分别留证 | 学习 CUDA、MoE 或多模态时选做 |

L1 证明记录格式、校验规则与决策逻辑可用，不表示当前机器上的性能数字可以推广到其他环境。具体模型的命令、实验编号、样本与结论统一由[实验资产登记表](../../reference/experiment_assets.md)维护，导读只保留学习者需要的验收层次。
