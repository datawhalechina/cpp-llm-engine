# SmolVLM 视觉 Attention 原生架构对照

## 条件与结果

RTX 5070 Ti Laptop、CUDA 12.8、`sm_120`，固定图片、问题文本和四词元生成。视觉与语言 GEMV 均为 `q8-warp`，仅切换视觉 Attention。三个实现按正序、反序各运行一轮，每个进程先完成未计入服务时间的数值检查。配对值见 [paired.tsv](./paired.tsv)，聚合均值见 [summary.tsv](./summary.tsv)。

| batch | Warp Softmax 视觉比例 | Warp Softmax 端到端比例 | 协作点积端到端比例 |
| --- | --- | --- | --- |
| 1 | 0.8532 | 0.8767 | 0.9357 |
| 2 | 0.8494 | 0.8897 | 0.9719 |
| 4 | 0.9220 | 0.9142 | 0.9550 |

18 个单元全部通过 CPU/CUDA 和跨路径词元对照，同步/SSE、组批、计数和资源释放均通过。两条候选的初始视觉嵌入相对三阶段参考的最大绝对误差分别约为 `1.45e-4` 与 `1.37e-4`。输出词元均为 `378,2443,2744,253`。

## 原因证据

另采集 batch=4 的两条独立 Nsight Systems 时间线。基线的 12 次视觉 Softmax 合计 `170.517 ms`，Warp 候选合计 `9.926 ms`，约减少 `94.2%`。Score 与 Value 的映射和完整 Score 工作区保持不变，因此这不是融合 Attention，也没有消除二次方存储。剖析会引入额外开销；采用判断使用前面的未剖析墙钟样本。

## 决策与未结问题

保留显式候选，默认仍为 `ThreeStage`。当前证据只覆盖一台设备、一个输入和两轮样本。

在正式矩阵前，一次原生构建的 batch=1 服务检查失败：模型四词元对照正常，服务 SSE、Decode 计数和后续独立批次检查未通过。原始输出保留在 [preflight-failed.txt](./preflight-failed.txt)，不参与性能统计。增加失败诊断后，单独重跑、完整矩阵及后续剖析均通过；失败原因尚未确认，不能将重跑成功写成修复完成。默认路径的升级仍需继续定位该服务失败并扩大稳定性验证。

更早一次在 GPU 不可见环境中构建的回退架构实验已中止，不属于本目录的性能证据。当前产物的设备代码列表、二进制校验值、源代码差异和资产校验值均随结果保留。

## 后续诊断与顺序修正

后续一次 batch=1 复测中，HTTP/SSE 与实际服务计数通过，但检查器额外执行的串行/独立批执行对照失败，见 [independent-batch-failed.txt](./diagnostics/independent-batch-failed.txt)。另一轮被 SIGTERM 中止，没有形成完整结果，也未计入性能统计。这些现象不能直接归为同一个根因。

异步服务现通过内部 `snapshot().last_failure` 保留最近收集的失败请求 ID 和原因，检查器同时记录独立批次的失败原因。CPU 注入测试覆盖预填充失败、解码失败和执行异常，并检查释放后的诊断、下一个成功请求、HTTP/SSE 的通用错误响应。

在顺序修正之前，完整原生单元的 Compute Sanitizer memcheck 检查报告 [0 errors](./diagnostics/smolvlm-batch1-memcheck.txt)，程序全部检查通过。该工具运行不参与性能统计，也不能据此排除时序缺陷。

静态检查发现行指针表先在默认流上传、后由非阻塞流读取，缺少显式依赖。现改为在所属执行流上传，上传源由缓存持有；GPU 测试覆盖临时数组生命周期、三种缓存键及 32 次排队收集。修正后四次独立原生 batch=1 进程均通过，原始输出保存在 `diagnostics/ordered-upload-run-1.txt` 至 `ordered-upload-run-4.txt`。

这证明已修正已知顺序风险并通过当前回归，尚不足以确认此前偶发失败的根因。原性能矩阵对应修正前版本；修正后的四次结果只用于正确性与稳定性检查，不更新前面的性能比例，也不升级默认 Attention。

## 进程内资源生命周期复验

补充诊断后，分别在两个进程内执行 `batch=1/2` 各两轮验收。每轮重新加载模型并创建 Context、服务和工作区，只复用进程与 CUDA 运行时。仍使用本目录的 RTX 5070 Ti Laptop、CUDA 12.8、原生 `sm_120`、`test-1.jpeg` 和问题 `What is in the picture?`；视觉、语言 GEMV 均为 `q8-warp`，Attention 固定为 `three-stage`。

四轮均通过生成对照、Completion/SSE、计数、释放及独立双请求串行/批执行对照。新增检查还要求重复执行器、重复请求编号、错误长度、未 Prefill 的 Decode 和 Prefill 后的错误位置被拒绝，输出与 Context 不变；随后用同一对执行器完成正常批执行。原始输出见 [batch=1](./diagnostics/inprocess-batch1.txt)、[batch=2](./diagnostics/inprocess-batch2.txt)，源码与二进制校验值见 [inprocess-validation.sha256](./diagnostics/inprocess-validation.sha256)。

复现时，在 `run_cuda_smolvlm_context.sh` 中固定上述模型、图片和问题，将最后五个参数设为 `1 q8-warp q8-warp three-stage 2` 或 `2 q8-warp q8-warp three-stage 2`；最后的 `2` 表示同一进程内的验收轮数。直接运行可执行文件时，相应参数是 `--service-batch 1|2 --vision-gemv q8-warp --language-gemv q8-warp --vision-attention three-stage --validation-runs 2`。

本次未复现此前偶发失败。错误现在携带执行阶段、请求编号或预期/实际位置，后续应保留首次失败现场继续定位。本节仅增加正确性与生命周期证据，不合并到前面的性能统计，也不改变默认 Attention。

## 共享模型连续多批复验

随后增加 `--service-rounds`：同一视觉管线、语言模型、异步服务和 Runner 连续处理多批请求，每批仅创建新的请求 Context。固定 `q8-warp` 视觉/语言路径及 `three-stage` Attention，每个进程处理四批，首次失败即停止。

| batch | 图片 | Prompt | 原始输出 |
| --- | --- | --- | --- |
| 1 | `llama.cpp/tools/mtmd/test-1.jpeg` | `What is in the picture?` | [四批结果](./diagnostics/shared-service-batch1.txt) |
| 2 | `llama.cpp/tools/mtmd/test-1.jpeg` | `Describe the picture in one sentence.` | [四批结果](./diagnostics/shared-service-batch2.txt) |
| 4 | `code/multimodal/tests/fixtures/two_by_two.ppm` | `What is in the picture?` | [四批结果](./diagnostics/shared-service-batch4.txt) |

12 批、28 个请求全部通过。每组先建立 CPU/CUDA 四词元参考，后续服务输出均与该参考一致；`batch=1` 交替使用同步响应和 SSE，`batch=2/4` 每批同时覆盖两者。每批累计 accepted/completed/released 相等，失败、取消和超时均为零，等待与运行请求归零；弱引用确认请求执行器已销毁。相同形状的 Decode 工作区始终为一个；`batch=2/4` 的 Packed Prefill 工作区也始终为一个，`batch=1` 为零。

复现时按表选择图片、Prompt 和 batch，设置 `MULTIMODAL_CUDA_SERVICE_ROUNDS=4` 后运行 `run_cuda_smolvlm_context.sh`，最后五个参数为 `<batch> q8-warp q8-warp three-stage 1`。其中最后的 `1` 表示模型只加载一轮，四批共享该模型；源码、二进制和输入文件校验值见 [shared-service.sha256](./diagnostics/shared-service.sha256)。较早的 `inprocess-validation.sha256` 记录上一阶段版本，不与本次产物混用。

这三组负载未复现此前偶发失败，仍不足以确认根因，也未覆盖全部图片、长度和 batch 组合或长时间运行。多批阶段时间是累计值，仅用于诊断，不作为新的性能对照，也不据此升级默认 Attention。
