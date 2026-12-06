# Chapter 09 代码：性能证据与优化决策

本目录把一次性能实验整理成可复查证据：固定环境和负载，通过正确性检查，保存逐轮样本，再比较实现差异。原理与学习顺序见 [`Chapter09 导读`](../../source/chapter09_performance/next/intro.md)，已归档实验的负载、结果路径和适用边界见[实验资产登记表](../../source/reference/experiment_assets.md)。

## 代码架构

Chapter08、Chapter10 或专项计算核入口产生原始样本；性能基准记录端到端结果，性能剖析附件解释热点原因。导入器把已有样本转换为 `EvidenceRecord`，专项 A/B 和矩阵实验保留配对顺序与负载维度。`EvidenceRecord::valid()` 检查格式、环境、负载和正确性；`summarize()` 从逐轮样本生成统计值；两份记录有效且可比时，`compare()` 给出决策。

```text
Runtime / Scheduler / Service / Kernel
              │
      ┌───────┴────────┐
      ▼                ▼
Benchmark 样本      Profiler 附件
端到端与保护指标    阶段 / Kernel / 硬件原因
      │                │
      └───────┬────────┘
              ▼
正确性 + 身份 + 配对顺序 + 适用范围矩阵
              │
              ▼
EvidenceRecord / 专项决策 -> KEEP / REJECT / 重测
```

| 阶段 | 输入 | 代码入口 | 输出 |
| --- | --- | --- | --- |
| 规范化 | 服务或批执行原始 JSON | `import_legacy_evidence.mjs` | evidence v2 JSON |
| 校验 | 单份 evidence | `EvidenceRecord::valid()` | 有效记录或字段错误 |
| 聚合 | 逐轮 `MeasurementSample` | `summarize()` | 数量、范围、均值和中位数 |
| 比较 | baseline、experiment 与策略 | `compare()` | 独立决策记录 |

## 阅读顺序与资产

| 顺序 | 资产 | 阅读重点 | 验证 |
| --- | --- | --- | --- |
| 1 | `statistics.h/.cpp` | 统计值怎样从原始样本产生 | `chapter09_statistics_test` |
| 2 | `evidence_record.h/.cpp` | 环境、负载和正确性字段 | `chapter09_evidence_contract_test` |
| 3 | `comparison.h/.cpp` | 可比性、主指标和保护指标 | `chapter09_comparison_test` |
| 4 | `import_legacy_evidence.mjs` | 旧结果怎样进入统一格式 | `chapter09_legacy_import_test` |
| 5 | `results/raw/`、`results/evidence/` | 原始样本和统一记录 | `chapter09_versioned_evidence_test` |
| 6 | `results/benchmark/`、`results/profile/` | A/B 结果与性能剖析附件 | 实验资产登记表 |

比较前必须确认两份记录各自有效，并且模型、后端、设备、硬件、构建信息与负载一致。主指标改善用于判断收益，延迟、吞吐、内存和正确性保护指标用于阻止以明显回退换取单项提升。

## 运行默认验证

从仓库根目录运行：

```bash
bash code/chapter09_performance/scripts/run.sh
```

脚本运行统计、记录格式、旧结果导入、真实样本转换和比较决策测试。它验证数据处理流程；真实性能由下面的专项入口测量。

旧结果保留逐轮样本时，可以转换为统一记录：

```bash
node code/chapter09_performance/scripts/import_legacy_evidence.mjs \
  --input code/chapter09_performance/results/legacy/chapter07_cpu_baseline.json \
  --output-dir /tmp/chapter09-evidence
```

迁移器要求输入保留逐轮样本；只有均值或 P50 的历史文件继续作为只读参考。

## 选择实验入口

先根据问题选择入口，并区分局部计算核、完整运行时、调度和服务四层证据。

### CPU 与 MoE

| 要回答的问题 | 入口 |
| --- | --- |
| 真实服务样本能否进入统一 evidence | `scripts/run_real_evidence.sh service` |
| 全层权重缓存怎样交换时间与常驻内存 | `scripts/run_qwen15_moe_layer_cache.sh` |
| 按专家分组能否减少重复权重解码 | `scripts/run_qwen15_moe_grouped_batch_ab.sh` |
| 分组执行能否穿过完整 Decoder | `scripts/run_qwen15_moe_batch_runtime_ab.sh` |
| DeepSeek MLA + MoE 完整 Decode 是否受益于专家分组 | `scripts/run_deepseek2_moe_batch_runtime_ab.sh` |
| 收益怎样随 batch 和 Decode 步数变化 | `scripts/run_qwen15_moe_batch_runtime_matrix.sh` |
| 收益能否穿过固定调度队列 | `scripts/run_qwen15_moe_scheduling_ab.sh` |
| 收益能否穿过动态请求接纳和终态释放 | `scripts/run_qwen15_moe_service_ab.sh` |

这些入口采用固定负载、正确性闸门和反向执行顺序。具体实验编号、样本数量、结果数值与结论范围只在[实验资产登记表](../../source/reference/experiment_assets.md#cpu-runtimedecoder-与服务实验)维护。

### CUDA

| 要回答的问题 | 入口 |
| --- | --- |
| 端到端时间主要落在哪些 Kernel | `scripts/run_cuda_profile.sh` |
| 三阶段与融合在线 Attention 怎样比较 | `scripts/run_cuda_attention_ab.sh` |
| 分页 Tensor Prefill 是否优于逐词元路径 | `scripts/run_cuda_paged_prefill_ab.sh` |
| 双请求张量组批是否优于顺序解码 | `scripts/run_cuda_batch_ab.sh` |
| 分页融合 Attention 是否值得替换默认路径 | `scripts/run_cuda_paged_attention_ab.sh` |
| Q4_K/Q6_K GEMV 怎样随 batch 扩展 | `scripts/run_cuda_quantized_gemv_matrix.sh` |
| 自适应 tile 的局部原因指标是否成立 | `scripts/run_cuda_adaptive_gemv_ab.sh` |
| 自适应 tile 是否改善真实 Decode | `scripts/run_cuda_adaptive_gemv_runtime_ab.sh` |
| 收益能否跨 batch、上下文和 Decode 步数保持 | `scripts/run_cuda_adaptive_gemv_runtime_matrix.sh` |
| DeepSeek 跨请求 grouped MoE 是否改善完整 CUDA Decode | `scripts/run_deepseek2_cuda_grouped_moe_ab.sh` |
| DeepSeek grouped Decode 的时间落在哪些 Kernel 与同步点 | `scripts/run_deepseek2_cuda_grouped_moe_profile.sh` |
| DeepSeek 分页 MLA 相对连续 MLA 的端到端代价是多少 | `scripts/run_deepseek2_cuda_paged_mla_ab.sh` |
| DeepSeek 整段 Tensor Prefill 相对逐词元调用能减少多少时间 | `scripts/run_deepseek2_cuda_tensor_prefill_ab.sh` |
| DeepSeek 长 Prefill 在指定 MLA 路径下的时间落在哪里 | `CHAPTER09_DEEPSEEK2_TENSOR_PREFILL_PROFILE_MLA_PATH=absorbed bash scripts/run_deepseek2_cuda_tensor_prefill_profile.sh` |
| MLA 权重吸收能否降低长度 32/128 的完整 Prefill 时间 | `scripts/run_deepseek2_cuda_absorbed_mla_ab.sh` |
| 设备端行收集与加权散回能否替代 MoE 逐行复制 | `scripts/run_deepseek2_cuda_moe_dispatch_ab.sh` |
| Q2_K 与 IQ4_NL 的 batch 扩展和首要停顿原因是什么 | `scripts/run_deepseek2_cuda_gemv_matrix.sh` |
| 32 线程 IQ4_NL 是否优于通用 256 线程归约 | `scripts/run_deepseek2_cuda_iq4_warp_ab.sh` |
| IQ4_NL 单 Warp 收益能否进入完整 27 层 Prefill | `scripts/run_deepseek2_cuda_iq4_warp_runtime_ab.sh` |
| Q2_K 单线程束载荷复用能否减少 L1TEX 等待 | `scripts/run_deepseek2_cuda_q2_warp_ab.sh` |
| 固定 IQ4_NL 优化后，Q2_K 收益能否进入完整 Prefill | `scripts/run_deepseek2_cuda_q2_warp_runtime_ab.sh` |
| Q2_K/IQ4_NL 优化后，完整 Prefill 的热点迁移到哪里 | `scripts/run_deepseek2_cuda_optimized_profile.sh` |
| Q3_K 位平面与分组 scale 复用能否改善融合 GEMV | `scripts/run_deepseek2_cuda_q3_warp_ab.sh` |
| 固定 Q2_K/IQ4_NL 优化后，Q3_K 收益能否进入完整 Prefill | `scripts/run_deepseek2_cuda_q3_warp_runtime_ab.sh` |
| 设备 Router 能否替代每层完整 hidden 回传 | `scripts/run_deepseek2_cuda_device_router_ab.sh` |
| 设备 Router 接入后还剩哪些 Host/Device 往返 | `CHAPTER09_DEEPSEEK2_OPTIMIZED_PROFILE_GEMV_PATH=all-warp CHAPTER09_DEEPSEEK2_OPTIMIZED_PROFILE_MOE_PATH=device-router bash scripts/run_deepseek2_cuda_optimized_profile.sh` |
| 设备端专家分组能否替代 Host 建表与小型 H2D | `scripts/run_deepseek2_cuda_device_grouping_ab.sh` |

CUDA 入口需要相应模型、CUDA Toolkit，性能剖析入口还需要 Nsight Systems 或 Nsight Compute。Profiler 附件用于解释原因，不能替代端到端 A/B 决策。已归档 CUDA 结果与默认路径结论见[实验资产登记表](../../source/reference/experiment_assets.md#多模态cuda-与正确性资产)。

首次使用 `nsys` 或 `ncu` 时，先阅读 [`09.4 按问题选择性能剖析工具`](../../source/chapter09_performance/next/04_profiling_tools.md)。该节给出工具检查、报告导出、指标阅读和从计算核原因返回端到端 A/B 的完整顺序；本页只维护稳定的代码入口。

DeepSeek Tensor Prefill 剖析入口通过 `CHAPTER09_DEEPSEEK2_TENSOR_PREFILL_PROFILE_MLA_PATH=legacy|absorbed` 显式选择路径，默认值为 `absorbed`。结果元数据会记录该选择，避免把优化前后的 Kernel 分布混在同一结论中。

DeepSeek 量化 GEMV 使用两级证据。格式矩阵固定权重形状与批大小，定位 Q2_K 和 IQ4_NL 的主要停顿；格式专用 A/B 只改变线程组织，并以 CPU 参考结果、执行指令和吞吐解释变化。真实模型实验再逐项叠加已经验证的优化，完整 27 层预填充保持 logits 一致且端到端时间改善后，工厂才切换默认路径。设备 Router、设备端专家分组和热点迁移的实验编号、配置与结果见[实验资产登记表](../../source/reference/experiment_assets.md)。

### 多模态

| 要回答的问题 | 入口 | 当前证据 |
| --- | --- | --- |
| CPU 动态切图、视觉编码、语言生成和服务的端到端时间怎样分布 | `code/multimodal/scripts/run_real_service_benchmark.sh` | 重复样本、阶段统计、固定输出和资源释放 |
| CUDA 视觉流水线与图文生成是否保持 CPU 语义 | `code/multimodal/scripts/run_cuda_smolvlm_context.sh ... mixed-prompt` | 完整图文序列、四词元生成和 CPU/CUDA 对照 |
| CUDA 服务能否接收图像请求并组批 Prefill/Decode | `code/multimodal/scripts/run_cuda_smolvlm_context.sh ... mixed-service` | JSON/Base64 图片、同步/SSE、双请求组批和终态释放 |
| 请求 batch 与文本长度怎样改变各阶段耗时 | `code/chapter09_performance/scripts/run_cuda_smolvlm_pipeline_matrix.sh` | 图片解码、预处理、视觉执行、embedding 组装、语言 Prefill、Decode；保存逐轮样本、均值、单请求耗时和视觉占比 |
| 视觉 batch 增长时设备时间落在哪些计算核和搬运 | `code/chapter09_performance/scripts/run_cuda_smolvlm_pipeline_profile.sh` | CUDA Profiler API 限定真实服务区间；batch 1/4 显示 Q8_0 GEMV 占主导，行打包、解包与设备复制不是主要耗时 |
| Q8_0 单 Warp 是否改善视觉执行和端到端时间 | `code/chapter09_performance/scripts/run_cuda_smolvlm_q8_warp_ab.sh` | batch 1/2/4、两轮反向顺序、CPU/CUDA 词元与服务终态；三档端到端均改善 |
| Packed Prefill 是否优于串行 Context Prefill | `code/chapter09_performance/scripts/run_cuda_smolvlm_prefill_ab.sh` | 两个等长图文请求共同执行 Linear/FFN，Attention 保持请求级 K/V 隔离；两轮端到端均回退，因此只保留显式实验路径 |

阶段矩阵先固定图片和视觉网格，只改变请求 batch 与问题文本长度。它用于判断时间增长发生在视觉执行、语言 Prefill 还是 Decode；`matrix.tsv` 保留逐轮值，`summary.tsv` 给出聚合结果。RTX 5070 Ti Laptop 的矩阵与 Nsight Systems 证据把热点收敛到视觉 Q8_0 多行权重复用。随后 EXP-MM-CUDA-03 用反向顺序 A/B 验证单 Warp 候选，batch 1/2/4 的端到端比例为 `0.568/0.640/0.613`，因此 SmolVLM 视觉入口采用该路径；`adaptive` 继续作为显式基线。

## 结果目录

视觉 Attention 使用独立的三路径对照，固定视觉与语言 GEMV 为 `q8-warp`，只切换 `three-stage`、`warp-softmax` 和 `cooperative`：

```bash
CUDA_HOME=/usr/local/cuda-12.8 \
CHAPTER09_SMOLVLM_ATTENTION_RESULT_DIR=/tmp/cpp-llm-smolvlm-attention-revalidation \
bash code/chapter09_performance/scripts/run_cuda_smolvlm_attention_ab.sh
```

默认覆盖 batch 1/2/4 和两轮反向顺序，保存 `paired.tsv`、`summary.tsv`、原始输出、资产校验值和设备信息。每个单元检查 CPU/CUDA 与跨路径词元一致、服务响应、组批和资源释放；`batch=1` 的单批计时使用 SSE，同步响应由多批稳定性预检覆盖。初始视觉数值对照在服务计时之外，性能采用仍需检查逐轮和端到端比例。可用 `CHAPTER09_SMOLVLM_ATTENTION_BATCHES`、`CHAPTER09_SMOLVLM_ATTENTION_ROUNDS` 和 `CHAPTER09_SMOLVLM_ATTENTION_RESULT_DIR` 调整实验。

计时前，默认路径和 Warp Softmax 分别在每个 batch 下复用模型、服务和工作区处理四批请求。`CHAPTER09_SMOLVLM_ATTENTION_STABILITY_ROUNDS` 可设置为 `2..16`；每批检查响应、计数、执行器销毁和工作区复用，首次失败立即停止。通过后才运行单批性能单元，固定 `--service-rounds 1`，并检查错误输入拒绝结果与计时数值有效性。稳定性累计耗时不进入性能表。结果目录必须为空，避免重跑覆盖失败现场；换图片或问题时也应指定新的目录。

扩展输入或生成长度时，可先设 `CHAPTER09_SMOLVLM_ATTENTION_STABILITY_ONLY=1`，只运行基线与 Warp Softmax 的共享模型验收，不产生性能表。图片和问题使用 `SMOLVLM_IMAGE_PATH`、`SMOLVLM_QUESTION`，生成上限使用 `CHAPTER09_SMOLVLM_ATTENTION_GENERATION_TOKENS=8`（`4..32`，默认 `4`）。每组另起结果目录；此模式通过只证明该组正确性与资源复用，不能解释为已完成性能 A/B 或默认采用。

脚本还检查二进制是否包含本机原生 cubin，保存设备代码列表、可执行文件校验值和未提交的代码差异。代码快照用 Node.js 序列化为 JSON，因此该专项实验也需要仓库文档工具使用的 Node.js 环境。EXP-MM-CUDA-05 的 `sm_120` 矩阵中，Warp Softmax 的端到端比例为 `0.877/0.890/0.914`；batch=4 的 Nsight Systems 显示视觉 Softmax 从约 `170.5 ms` 降到 `9.9 ms`。候选已通过 18 个单元，但前置检查曾出现一次尚未定位的服务失败，默认仍为三阶段。完整条件和失败记录见[实验分析](./results/benchmark/cuda/rtx5070ti-laptop-cuda12.8-smolvlm-vision-attention/analysis.md)。

性能剖析脚本另接受 `CHAPTER09_SMOLVLM_PIPELINE_PROFILE_ATTENTION_PATH`，默认 `three-stage`；指定候选时仍需显式固定视觉与语言 GEMV，保持与配对实验相同的实现组合。

流依赖修正后的独立复验见 [EXP-MM-CUDA-06](./results/benchmark/cuda/rtx5070ti-laptop-cuda12.8-smolvlm-vision-attention-revalidation/analysis.md)：24 批共享模型稳定性检查和 18 个性能单元均通过，Warp Softmax 端到端均值比例为 `0.874/0.916/0.912`。该结果与旧样本分开记录；目前仍仅覆盖一个图文负载，默认保持三阶段。

后续正确性验收分别增加了不同 Context 容量（[VAL-MM-CUDA-14](../../source/reference/experiment_assets.md#val-mm-cuda-14)）和完整 HTTP 长短问题混排（[VAL-MM-CUDA-15](../../source/reference/experiment_assets.md#val-mm-cuda-15)）。前者检查按请求分配容量后的取消补位与工作区复用，后者检查完整问题准备、响应归属、位置和释放；命令由[多模态代码说明](../multimodal/README.md)维护。这些结果扩充正确性证据，性能结论仍限于原配对负载。性能脚本在前置入口固定统一容量、清空第二问题参数，避免扩展验收变量改变原负载；默认 Attention 保持三阶段。

固定问题、切换两张同网格图片的请求隔离结果见 [VAL-MM-CUDA-16](../../source/reference/experiment_assets.md#val-mm-cuda-16)。它还逐份比较批量视觉输出与串行参考，并覆盖等长 Packed Prefill；这些正确性样本同样单独归档，性能前置入口会清空第二图片参数。

不同停止长度及补位检查登记为 [VAL-MM-CUDA-17](../../source/reference/experiment_assets.md#val-mm-cuda-17)。它通过测试指定停止词元，让短请求完成、长请求继续，再交替检查补位请求完成或取消；直接验证 ServiceCore 和真实 CUDA Runner，未将其当作自然 EOS 或网络性能结果。性能前置入口将 `MULTIMODAL_CUDA_LIFECYCLE_ROUNDS` 固定为 `0`。

异步 HTTP 的不同停止长度另由 [VAL-MM-CUDA-18](../../source/reference/experiment_assets.md#val-mm-cuda-18) 验证：按各自参考核对 3/8 词元、SSE 事件与位置，记录短请求先释放以及后续单请求 Decode。该模式可以与执行层补位同时运行，但两组计数独立；性能前置入口清空 `MULTIMODAL_CUDA_HTTP_STOP_TOKEN`，保持原计时负载。

完整 HTTP 请求补位见 [VAL-MM-CUDA-19](../../source/reference/experiment_assets.md#val-mm-cuda-19)：短请求释放、长请求前进一步后，受控暂停并等待第三个图片请求完成准备、进入提交缓冲，再检查新旧请求共同 Decode。该负载验证协议到执行层的交接，不用于流水线性能比较；性能前置入口将 `MULTIMODAL_CUDA_HTTP_REFILL` 固定为 `0`。

Q8_0 配对脚本默认比较视觉路径。比较语言端时，固定视觉为已经验证的 `q8-warp`，仅切换语言 Context 与批工作区：

```bash
CUDA_HOME=/usr/local/cuda-12.8 \
CHAPTER09_SMOLVLM_Q8_WARP_TARGET=language \
CHAPTER09_SMOLVLM_Q8_WARP_BATCHES=1,2,4 \
CHAPTER09_SMOLVLM_Q8_WARP_RESULT_DIR=/tmp/cpp-llm-smolvlm-language-q8-ab \
bash code/chapter09_performance/scripts/run_cuda_smolvlm_q8_warp_ab.sh
```

`paired.tsv` 同时保留视觉、语言 Prefill、Decode 与端到端值，`summary.tsv` 给出配对均值和候选/基线比例。脚本检查 CPU/CUDA 和跨实现的生成词元；执行通过与性能采用分别判定。两种实验使用不同的默认结果目录，避免互相覆盖。

EXP-MM-CUDA-04 已完成上述语言对照：batch 1/2/4 的端到端均值比例为 `0.750/0.824/0.813`，词元与终态释放一致。修复单向量接口的路径传递后重新采样，优化后 batch 1/4 剖析确认通用 Q8_0 GEMV 已消失；SmolVLM 运行入口采用 `q8-warp`，实验脚本继续显式构造两条路径。

优化后的原因复测也要固定两个选择。例如保持视觉为 `q8-warp`，检查语言候选的 batch 1/4：

```bash
CUDA_HOME=/usr/local/cuda-12.8 \
CHAPTER09_SMOLVLM_PIPELINE_PROFILE_VISION_GEMV_PATH=q8-warp \
CHAPTER09_SMOLVLM_PIPELINE_PROFILE_LANGUAGE_GEMV_PATH=q8-warp \
CHAPTER09_SMOLVLM_PIPELINE_PROFILE_RESULT_DIR=/tmp/cpp-llm-smolvlm-language-q8-profile \
bash code/chapter09_performance/scripts/run_cuda_smolvlm_pipeline_profile.sh
```

阶段矩阵对应使用 `CHAPTER09_SMOLVLM_PIPELINE_VISION_GEMV_PATH` 和 `CHAPTER09_SMOLVLM_PIPELINE_LANGUAGE_GEMV_PATH`。矩阵与剖析脚本默认都显式选择 `adaptive`，保留原始基线；服务运行入口的默认配置与实验基线分别维护。

| 路径 | 保存内容 | 是否参与决策 |
| --- | --- | --- |
| `results/raw/` | 未聚合的逐轮样本 | 是 |
| `results/evidence/` | 统一 schema 与比较决策 | 是 |
| `results/benchmark/` | 专项 A/B 和矩阵实验 | 通过正确性与可比性后参与 |
| `results/profile/` | nsys、ncu 和阶段归因附件 | 只解释原因 |
| `results/legacy/` | 重构前历史结果 | 仅追溯 |

默认脚本把临时结果写入 `/tmp`，仓库中的基线保持不变。归档结果的字段和登记位置见[实验资产登记表](../../source/reference/experiment_assets.md)。

### 导入旧版证据

保留逐轮 `samples` 的旧结果可以转换为统一证据；只有聚合值的文件继续作为历史参考：

```bash
node code/chapter09_performance/scripts/import_legacy_evidence.mjs \
  --input code/chapter09_performance/legacy/chapter07_benchmark/results/tinyllama_real_batch_scalar.json \
  --output-dir /tmp/chapter09-evidence
```

升级旧基线时使用原负载重新测量，聚合值不能反向生成原始样本。

## 扩展入口

新增性能入口时按以下顺序建设：

1. 定义负载、baseline、候选实现、主指标和保护指标。
2. 让两条路径通过相同的正确性闸门。
3. 保存逐轮样本，并用反向顺序或独立进程控制执行顺序影响。
4. 从局部计算逐层复核到 Decoder、Runtime、Scheduler 或 Service。
5. 用矩阵说明结论覆盖的 batch、上下文和 Decode 步数。
6. 将结果登记到实验资产表，并在本页保留稳定入口。

CPU、CUDA、多模态和服务实验复用同一证据结构；平台专属 profiler 只负责归因，不改变统一比较规则。
