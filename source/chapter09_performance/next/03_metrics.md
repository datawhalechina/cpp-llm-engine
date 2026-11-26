# 09.3 选择指标并保存统计证据

不同指标回答不同问题。单请求延迟不能代替多请求吞吐，平均延迟也不能说明尾部请求是否被长期等待。

请求延迟、吞吐和加速比的统一计算口径见 [`F-PERF-01`](../../reference/formulas.md#f-perf-01) 和 [`F-PERF-02`](../../reference/formulas.md#f-perf-02)。

| 指标 | 计算范围 | 主要回答 |
| --- | --- | --- |
| 端到端墙钟时间（end-to-end wall-clock time） | Host 入口开始到结果可用的真实经过时间 | 学习者或调用方实际等待多久 |
| 总延迟 | 请求进入到结束 | 一个请求多久完成 |
| TTFT | 请求进入到首个输出词元 | 用户多久看到首次响应 |
| ITL | 相邻输出词元的时间间隔 | 流式输出是否平稳 |
| 吞吐 | 完成词元数 / 总时间 | 系统单位时间完成多少工作 |
| 逐请求完成时间分布（扩展） | 多请求各自结束时间 | 公平性和尾延迟是否恶化 |
| 峰值内存 | 实验期间最大占用 | 当前模型和并发是否能放入设备 |

指标名称必须带清楚的统计范围。例如 `decode_tokens_per_second` 与端到端 `tokens_per_second` 不能当成同一个数字比较。

当前 evidence v2 的 `MeasurementSample` 保存每轮总时间、Prefill、Decode、TTFT、ITL、吞吐和峰值内存的单值，不保存每个请求的完成时间数组。因此它可以比较典型延迟与吞吐，不能直接计算请求级 `p90`、`p99` 或公平性。需要研究尾延迟时，应在专项原始结果中保存逐请求时间，再扩展统一证据结构后进入比较器。

墙钟时间也称经过时间（elapsed time）。它按真实时钟计算，期间的 CPU/GPU 计算、同步、数据搬运、调度和等待都会推进计时。CPU time 只统计进程实际占用 CPU 的时间，CUDA Event 只测同一 stream 上两个事件之间的设备工作；两者都不能单独替代端到端墙钟时间。

## 先区分 Prefill 和 Decode

Prefill 一次处理多个输入词元，常表现为较大的矩阵计算；Decode 每步产生一个新词元，更容易受权重读取、K/V 访问和调度开销影响。只记录总时间会掩盖两类路径的变化方向。

| 现象 | 优先核对 |
| --- | --- |
| TTFT 上升、ITL 稳定 | Prompt 长度、Prefill 算子与排队 |
| TTFT 稳定、ITL 上升 | Decode、K/V 访问与每步调度 |
| 吞吐上升、尾延迟恶化 | Batch 大小、公平性与等待时间 |
| 延迟不变、内存上升 | K/V 容量、临时 Tensor 与缓存释放 |

多模态请求还要把输入阶段拆开。图片解析与预处理发生在 Host，Vision Encoder 与 Projector 主要在设备执行，图文 embedding 组装连接视觉输出和语言模型，之后才进入语言 Prefill 与逐步 Decode。把这些阶段合成一个“多模态耗时”，无法判断增加请求数后究竟是视觉执行还是语言模型成为瓶颈。

多模态阶段矩阵的具体实现与优化过程放在 [`09.6 流水线优化`](./06_pipeline_optimization.md)。本节只固定各类请求共用的指标语义。

## 把指标放入同一样本

<a href="https://github.com/datawhalechina/cpp-llm-engine/blob/main/code/chapter09_performance/include/chapter09_performance/evidence_record.h"><code>MeasurementSample</code></a> 在一轮测量中同时保存总时间、Prefill、Decode、TTFT、ITL、吞吐和峰值内存。这使同一请求的阶段数据共享负载和环境身份，不需要在多个文件中猜测它们是否来自同一次运行。

运行 `bash code/chapter09_performance/scripts/run.sh` 后，`chapter09_evidence_contract_test` 应确认所有样本都是非负有限值，且总时间和吞吐为正。

## 保存样本，再生成统计结果

单次运行容易受到缓存、频率和后台负载影响。结果文件应保留原始样本，聚合值用于快速阅读，二者不能互相替代。

当前 `SampleStatistics` 保存下面五项统计量：

| 字段 | 用途 |
| --- | --- |
| `count` | 确认样本量 |
| `min` / `max` | 观察波动范围和异常值 |
| `mean` | 观察总体平均成本 |
| `median` | 降低少量异常值对典型结果的影响 |

样本量足够时可以额外计算 `p90` 或 `p99` 观察尾部；它们尚未进入当前 evidence v2 的 `SampleStatistics`，也不适合样本很少的教学实验。

## 统一证据记录

测量记录只保存事实；A/B 决策记录引用两份测量，再保存策略和结论。这样修改回退阈值时，不需要重写原始实验结果。

| 测量记录部分 | 必要内容 |
| --- | --- |
| 身份 | `schema_version`、`experiment_id`、`workload_id` |
| 环境 | model、backend、device、hardware、host concurrency、build、compiler |
| 负载 | 请求数、输入/输出长度、执行模式、预热与迭代数 |
| 正确性 | 是否通过及检查项 |
| 样本 | 每轮总时间、阶段时间、吞吐和内存 |
| 聚合 | count、min、max、mean、median |

同一批请求的 prompt 长度可以不同。长度一致时只使用 `prompt_tokens_per_request`；长度不一致时只使用与请求一一对应的 `prompt_tokens` 数组，例如 `[6, 1]`。schema v2 拒绝同时填写两种表达，比较器也会核对逐请求长度，避免把不同输入规模的实验放进同一结论。

| 对比记录部分 | 必要内容 |
| --- | --- |
| 引用 | baseline 与 experiment 的身份 |
| 可比性 | 负载和关键环境字段是否一致 |
| 策略 | 显式主指标，以及延迟、吞吐和内存允许的回退阈值 |
| 变化 | 延迟、吞吐和阶段差异 |
| 决策 | `KEEP`、`REJECT`、`NOT_COMPARABLE` 或 `INVALID` |

## 验证样本与聚合值

<a href="https://github.com/datawhalechina/cpp-llm-engine/blob/main/code/chapter09_performance/src/statistics.cpp"><code>summarize()</code></a> 对样本副本排序，计算 count、min、max、mean 和 median；<a href="https://github.com/datawhalechina/cpp-llm-engine/blob/main/code/chapter09_performance/src/evidence_record.cpp"><code>EvidenceRecord::summary()</code></a> 把同一规则应用到每个指标。执行：

```bash
bash code/chapter09_performance/scripts/run.sh
```

`chapter09_statistics_test` 应通过空样本、奇数样本、偶数样本和输入顺序无关性检查；`chapter09_evidence_contract_test` 应确认 JSON 同时保留身份、原始样本和聚合值。下一节在这份记录之外增加更细的热点证据。
