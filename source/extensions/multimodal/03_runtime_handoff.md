# 投影层与运行时交接

Vision Encoder 输出仍按 Patch 保存。IDEFICS3 Projector 先合并空间相邻的隐藏状态，再映射到语言模型隐藏宽度；组装器随后用视觉向量替换文本序列中的图片占位位置。

空间合并与 Projector 的矩阵 shape 见 [`F-MM-04`](../../reference/formulas.md#f-mm-04)，文本与视觉嵌入的拼接关系见 [`F-MM-03`](../../reference/formulas.md#f-mm-03)。

## 空间合并与宽度映射

每边合并 4 个 Patch 时，一个 Projector 输入由 `4×4` 个视觉隐藏状态拼成。隐藏宽度为 768 时，合并向量宽度为 `16×768=12288`；Linear 再把它映射到语言模型宽度 960。

```text
[1024, 768] Vision Encoder output
  -> [64, 12288] spatial merge
  -> [64, 960] Projector output
```

拼接顺序固定为 `dy -> dx -> hidden`。这个约定决定权重读取和视觉位置，不能把空间窗口当作任意 16 行进行拼接。

![IDEFICS3 Projector 的空间合并与宽度映射](../../assets/diagrams/idefics3-projector.svg)

## 组成统一嵌入序列

Prompt 解析产生文本片段和图片片段。文本词元经过 Token Embedding，图片经过 Vision Encoder 和 Projector；两者宽度相同后，组装器在图片占位位置展开一行或多行视觉嵌入。

输出来源映射记录每一行来自文本位置还是视觉输入，用于检查多图片顺序和定位错误。语言 Decoder 只接收连续的 `[positions, hidden]`，后续计算不需要区分某行最初来自词元还是图片。

![文本占位符展开为视觉嵌入](../../assets/diagrams/multimodal-embedding-composition.svg)
![SmolVLM Prompt、图片块与 Decoder 序列](../../assets/diagrams/smolvlm-prompt-chunks.svg)

## 纯文本与图文输入的差别

纯文本经过 Tokenizer 和 Token Embedding 后即可进入语言 Decoder。图文输入多出图片预处理、Vision Encoder、Projector 和嵌入组装；这些阶段把图片转换为与文本嵌入同宽的向量。两条路径形成统一 embedding 后，共用 Language Decoder、Prefill、Decode、K/V Cache、调度与服务。

![纯文本输入与图文输入的执行路径对比](../../assets/diagrams/text-vs-multimodal-input.svg)

## 进入生成运行时

`EmbeddingRequestExecutor` 持有统一嵌入和独立 Decoder Context，并实现 Chapter06 的 `RequestModelExecutor`。Prefill 消费整段嵌入，后续 Decode 消费上一步生成词元。

| 交接点 | 输入 | 输出 | 所有者 |
| --- | --- | --- | --- |
| 图片管线 | 图片、Prompt、模型配置 | 文本/视觉嵌入 | 多模态输入处理器 |
| 引擎适配 | 统一嵌入、Decoder Context | `RequestModelExecutor` | 单个请求 |
| Chapter06 Runtime | Executor、生成配置 | 生成词元与请求终态 | Runtime / Request |
| Chapter07–08 | 语言 Context 和请求状态 | K/V 资源与执行计划 | Cache / Scheduler |
| Chapter10 ServiceCore | 服务请求、Executor Factory | 同步结果或 SSE 事件 | 服务核心 |

![多模态请求阶段与现有 Runtime 的交接](../../assets/diagrams/multimodal-runtime-stages.svg)

## 服务与性能边界

异步服务出错时，先分清请求准备、语言 Prefill、Decode 和响应写出四个阶段。内部快照 `last_failure` 保留已收集失败请求的编号和原因，批执行错误进一步说明阶段与位置；客户端仍接收通用错误响应。重复执行器、重复编号或长度、位置错误应在执行前被拒绝，Context 保持原位，后续正确请求仍能执行。

偶发问题还需从两个角度检查资源生命周期。`--validation-runs` 每轮重建模型、Context、服务和工作区，检查反复创建和销毁；`--service-rounds` 则让同一模型、服务和工作区连续处理多批新请求，检查旧请求是否实际释放、累计计数是否守恒，以及工作区是否按固定形状复用。两者均在首次失败时停止，命令见[多模态代码说明](https://github.com/datawhalechina/cpp-llm-engine/blob/main/code/multimodal/README.md)。性能实验还需明确模型复用方式和计时范围。多轮通过增加当前负载的验证证据，确认根因仍需首次失败时的阶段和原始原因。

视觉与语言计算核使用独立配置。当前 SmolVLM 入口两者均默认选择 Q8_0 单 Warp 路径；`--vision-gemv adaptive` 和 `--language-gemv adaptive` 分别保留旧实现。语言路径同时配置请求 Context 与批量工作区，覆盖 Prefill、单向量 LM Head 和批量 Decode。batch 1/2/4 的语言优化使端到端均值降至基线的约 `75%/82%/81%`，原始样本和优化后剖析见 [EXP-MM-CUDA-04](../../reference/experiment_assets.md#exp-mm-cuda-04)。

阶段指标分别记录图片解码、动态切图、Prompt 分词、Vision Encoder、Projector、嵌入组装和语言 Prefill。共享模型权重、请求中间量与进程 RSS 使用不同口径，比较前需要固定负载和统计范围。

图片请求包含问题、媒体类型和 Base64 数据。多模态请求准备收集器负责大小限制、解码与预处理，并在短窗口内把同网格图片送入一次视觉 batch；随后拆分输出、创建每请求 Executor。Chapter10 管理准入、Completion/SSE、断连和资源释放。后续增加 multipart、图片缓存或网格分桶时，仍复用相同准备边界。

长短问题的验收应保留完整文本：先分别建立 CPU Decoder 参考，再把两个问题放进真实 JSON/Base64 请求，由准备器重新分词并组装完整嵌入。较长问题需要更大的请求 Context，服务准入预算也要覆盖它，而 Attention 始终只读取各自历史。让两个问题轮流使用 Completion 与 SSE，可以检查响应是否绑定到正确请求；只重复同一问题或截取已有嵌入前缀，覆盖不到这条准备链路。当前可选入口在进程内验证 `HttpAdapter`，网络传输需单独测试。

检查图片归属时，应保持问题相同，只替换图片。两张原图经过预处理形成同一 Patch 网格，才能进入当前视觉批次；视觉输出按图片拆回，再各自替换 Prompt 中的占位。先检查每份输出与该图的串行参考一致，再检查生成词元，可以区分视觉槽位串位和后续请求状态串用。两个请求轮流使用普通响应与 SSE；每个请求只含一张图片，这与单个 Prompt 包含多张图片是不同的能力。

生命周期验收还要让请求在不同时间结束：短请求交还 Context 后，长请求从原有位置继续，新请求再取得空闲槽位。停止词元触发的是正常完成，服务主动取消则单独计数；两者都应归还资源。真实 CUDA 的附加验收复用完整嵌入，检查 ServiceCore 的补位与取消；独立 HTTP 停止验收则重新准备图片请求，交换普通响应与 SSE，核对各自参考序列、停止后的资源回收顺序和批次收缩。两组场景分别计数，网络 socket 行为继续单独验证。

完整 HTTP 补位还要经过图片准备。当前验收先确认短请求释放、长请求独立继续，再暂停模型步，让第三个真实图片请求完成解析和视觉编码，进入提交缓冲后恢复调度，核对它与长请求实际共同解码。这个受控顺序用于检查接口交接与 Context 隔离；实际服务中图片准备能否与解码高效重叠，则由独立性能负载测量。

图文嵌入、32 层 Decoder、真实 Prompt、动态切图服务和 CUDA Context 的固定结果统一查[多模态验证资产](../../reference/experiment_assets.md#多模态cuda-与正确性资产)。CUDA 路径已把 6 个前缀文本词元、64 行视觉向量和 18 个后缀文本词元组成 `88x960` 序列，并复用 Chapter06 Runtime 完成四词元 CPU/CUDA 贪心生成对照。首个词元来自 Prefill logits，后续三个词元由逐词元 Decode 推进，因此四词元生成只增加三次 Context Decode。

服务验收让 Completion 与 SSE 请求先进入一次 `batch=2` 视觉流水线，再分别创建 CUDA Context。两个请求生成相同四词元并独立释放，说明 Chapter10 可以沿用统一终态管理。Chapter08 随后执行一次 Prefill 组批和三次 `batch=2` CUDA Decode，请求位置与 K/V 保持隔离。等长请求的 Packed Prefill 已能共享 Linear/FFN，并为每个请求单独执行多查询 Attention；两轮端到端结果仍慢于串行 Context，因此默认路径保持串行。

请求 batch 为 `1/2/4` 的阶段矩阵显示，视觉执行占端到端时间约 `72%～79%`。Nsight Systems 进一步将 batch 1/4 的计算核时间归因到 Q8_0 量化 GEMV，分别占约 `74%` 和 `82%`；batch 4 的行打包、解包计算核合计约 `1.64 ms`。定位证据见 [EXP-MM-CUDA-02](../../reference/experiment_assets.md#exp-mm-cuda-02)。

视觉路径随后改用单 Warp Q8_0 内核，让最多 8 行输入共享一次权重解码。batch 1/2/4 的两轮配对中，视觉耗时降至旧路径的约 `42.8%/55.5%/51.7%`，端到端降至 `56.8%/64.0%/61.3%`，因此 SmolVLM 入口默认采用该路径并保留 `adaptive` 基线。A/B 证据见 [EXP-MM-CUDA-03](../../reference/experiment_assets.md#exp-mm-cuda-03)。不同图片网格后续通过分桶或填充组成视觉 batch。继续阅读 [Python 与生产框架对照](./04_framework_comparison.md)，再按[多模态六任务学习计划](../../guides/multimodal_learning_plan.md)运行验证。
