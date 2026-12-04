# SmolVLM 视觉 Attention 同版本复验

## 条件与验收

EXP-MM-CUDA-06 在行指针表流依赖修正、批执行诊断和服务生命周期检查进入代码后重新测量。RTX 5070 Ti Laptop、CUDA 12.8、原生 `sm_120`；使用 `test-1.jpeg`、问题 `What is in the picture?` 和四词元生成，视觉与语言 GEMV 均固定为 `q8-warp`。

基线和 Warp Softmax 在 batch 1/2/4 下分别共享模型连续处理四批请求，共 24 批、56 个服务请求，全部通过。每批检查词元、响应、计数、执行器实际销毁和工作区复用；batch 1 交替覆盖 SSE 与同步响应。原始输出保存在 `stability-<path>-b<batch>.txt`。

随后按正序和反序各测一轮三种实现，共 18 个单批性能单元。所有单元通过 CPU/CUDA 与跨路径词元对照、服务响应、组批、释放和错误输入拒绝检查。稳定性累计时间不进入性能表；单批计时固定 `--service-rounds 1`，CPU/CUDA 数值检查在计时之外。batch 1 性能单元使用 SSE，另两种 batch 同时包含 Completion/SSE。

## 性能结果

| batch | 基线端到端均值 ms | Warp Softmax 均值 ms | 候选/基线 | 耗时降低 |
| --- | --- | --- | --- | --- |
| 1 | 489.116 | 427.268 | 0.8736 | 12.64% |
| 2 | 1023.410 | 937.868 | 0.9164 | 8.36% |
| 4 | 2128.721 | 1941.299 | 0.9120 | 8.80% |

Warp Softmax 的六个逐轮配对均快于基线。协作点积候选的端到端均值比例为 `0.9111/0.9251/0.9255`，在本次各 batch 均值上慢于 Warp Softmax。逐轮原值见 [paired.tsv](./paired.tsv)，均值见 [summary.tsv](./summary.tsv)。这些是端到端墙钟样本；本次未重新采集 Nsight，不把旧剖析时长当成本版本的阶段数据。

## 决策与下一步

本次支持继续保留 Warp Softmax 候选，但默认仍为 ThreeStage。当前只有一个图文负载和两轮计时，且此前偶发服务失败的根因仍未确认；本次未复现失败不等于已经定位或证明修复。下一步增加其他图片、Prompt 长度和更长生成的候选验收，再决定是否升级默认值。

本次只改进实验流程，没有改内核，也没有消除完整 Score 矩阵的二次方存储。它与 [EXP-MM-CUDA-05](../rtx5070ti-laptop-cuda12.8-smolvlm-vision-attention/analysis.md) 分开记录，不混算不同版本的样本。

## 跨输入与生成长度验收

后续仅扩展正确性覆盖，不采集新的性能表。两条路径在每组中分别共享模型运行四批请求，使用相同输入，默认内核不变。

| 输入与问题 | batch | 嵌入序列长度 | 生成上限与实际数量 | 原始结果 |
| --- | --- | --- | --- | --- |
| JPEG，`Describe the picture in one sentence.` | 2 | 83 | 8 / 8 | [基线](./coverage/jpeg-b2-g8/stability-three-stage-b2.txt)、[候选](./coverage/jpeg-b2-g8/stability-warp-softmax-b2.txt) |
| PPM 测试图，`What is in the picture?` | 4 | 82 | 8 / 8 | [基线](./coverage/ppm-b4-g8/stability-three-stage-b4.txt)、[候选](./coverage/ppm-b4-g8/stability-warp-softmax-b4.txt) |
| JPEG，要求描述主要物体、颜色与空间关系的长问题 | 1 | 103 | 16 / 16 | [基线](./coverage/jpeg-b1-g16/stability-three-stage-b1.txt)、[候选](./coverage/jpeg-b1-g16/stability-warp-softmax-b1.txt) |

新增 24 批、56 个服务请求全部通过，主服务共生成 512 个词元。八词元与十六词元请求分别执行 7 次与 15 次 Decode，最终 Context 位置、累计生成/释放计数、工作区复用和执行器销毁均通过。每组 CPU/CUDA 及跨路径完整词元序列一致，独立串行/双请求批执行和错误输入拒绝检查也通过。batch 1 在四批中交替覆盖 Completion 与 SSE，其他 batch 每批包含两者。

每组使用 `CHAPTER09_SMOLVLM_ATTENTION_STABILITY_ONLY=1`；完整问题、图片路径、输入校验值、二进制校验值及执行代码差异保存在各子目录的 `preflight-metadata.txt`、`assets.sha256`、`executable.sha256` 和 `source-diff.json`。当前驱动源码见 [coverage/driver-source.json](./coverage/driver-source.json)，各组 `driver-output.txt` 记录整组通过标志。生成上限为 `CHAPTER09_SMOLVLM_ATTENTION_GENERATION_TOKENS=8` 或 `16`，其他参数见上文。

两张输入中，一张是真实 JPEG，另一张是 `two_by_two.ppm` 测试图；它们都按现有固定网格预处理。这不是完整负载矩阵，也不覆盖同一批次内不同长度混排、不同视觉网格分桶或长时间运行。三组均未触发提前 EOS，相关计数逻辑保留正常停止语义，但本次不宣称已覆盖该分支。这里只增加候选稳定性证据，不扩大前面的性能结论，默认仍为 ThreeStage。

不设置新生成参数的旧命令也已复验：JPEG、问题 `What is in the picture?`、batch 2、三阶段路径、默认单批仍生成 `378,2443,2744,253`，Decode 调用为 3，原始输出见 [legacy-g4.txt](./coverage/legacy-g4.txt)。

## 真实 CUDA 执行层混长与缓存检查

VAL-MM-CUDA-13 取同一真实图文 embedding 的 `82/81/80` 行前缀，分别建立独立 CPU 贪心参考。前两个请求共同 Prefill、Decode 后，取消已有两个输出词元的第一个请求，单独推进剩余请求，再补入第三个 Context。实际覆盖 batch 2、1 和补位后的执行，输入长度不同，Prefill 使用串行 Context 路径而非等长 Packed Prefill。

本组负载的请求 Context 容量统一为最大输入长度加生成预算，即 86；改变的是实际位置和可见 K/V 长度。后续不同容量的复验见下一节。

| 视觉路径 | 轮数 | 接收 / 正常完成 / 取消 / 释放 | Decode 工作区 | 报告字节 | 行指针表 |
| --- | --- | --- | --- | --- | --- |
| ThreeStage | 16 | 48 / 32 / 16 / 48 | 2 | 2454272 | 10 |
| WarpSoftmax | 16 | 48 / 32 / 16 / 48 | 2 | 2454272 | 10 |

两组均通过 CPU 参考词元、取消前缀、位置、执行器实际释放和服务计数检查。每组首轮覆盖全部工作区形状后，报告字节和缓存行指针表数量在后续轮次均未增长。原始结果见 [baseline16.txt](./mixed-length/baseline16.txt)、[candidate16.txt](./mixed-length/candidate16.txt)；更早四轮检查单独保存在 [initial-baseline4.txt](./mixed-length/initial-baseline4.txt)，不重复计入上表。

报告字节沿用模型工作区的现有 `device_bytes()` 口径，不包含请求 K/V、缓存行指针表自身设备字节或整个模型显存。`cudaMemGetInfo` 在同步后采样，记录的是设备全局剩余内存，实际出现波动，不作为局部泄漏的精确判据。设备代码为原生 `sm_120`；源码与二进制、输入校验值见 [source-snapshot.json](./mixed-length/source-snapshot.json)、[assets.sha256](./mixed-length/assets.sha256)。

复现时，在多模态 `mixed-service` 命令前设置 `MULTIMODAL_CUDA_MIXED_LENGTH_ROUNDS=16`，生成上限保持默认 4，视觉路径分别为 `three-stage` 和 `warp-softmax`，双端 GEMV 均为 `q8-warp`。直接执行程序的选项为 `--mixed-length-rounds 16`，结束时要求 `mixed_cuda_embeddings_match: true` 和 `cpu_cuda_match: true`。

这证明当前固定前缀负载下的执行层最小闭环，不是三个完整自然语言问题的 HTTP 混排，也不是较大长度跨度、不同视觉网格或长时间运行。取消由测试控制器主动发起，不是自然 EOS。无新增性能 A/B，默认 Attention 保持不变。

## 不同 Context 容量复验

VAL-MM-CUDA-14 保留同一 `82/81/80` 行 embedding 前缀和四词元预算，将 Context 改为分别分配 `86/85/84` 的容量。每次创建后读取 `capacity_tokens()` 核对实际值，Runtime 的准入上界仍为 86。它只修改可选验收中的分配方式，生产 Factory 和默认 Attention 不变。

ThreeStage 与 WarpSoftmax 各 16 轮均通过，共 96 个请求：64 个正常完成、32 个取消，全部释放。CPU 参考词元、位置、取消补位和服务计数均一致。每条路径均缓存 2 个 Decode 工作区，报告容量 2454272 字节、行指针表 10 个，首轮覆盖形状后没有继续增长。原始输出见 [baseline16.txt](./context-capacity/baseline16.txt)、[candidate16.txt](./context-capacity/candidate16.txt)。

原默认策略另做四轮兼容性检查，实际容量保持 `86/86/86`，见 [shared4.txt](./context-capacity/shared4.txt)，不计入上述 96 个请求。代码与输入、二进制校验值见 [source-snapshot.json](./context-capacity/source-snapshot.json)、[assets.sha256](./context-capacity/assets.sha256)。

复现时，在前述 mixed-service 命令前同时设置 `MULTIMODAL_CUDA_MIXED_LENGTH_ROUNDS=16` 与 `MULTIMODAL_CUDA_MIXED_CONTEXT_CAPACITY=per-request`，分别选择两条视觉路径。直接运行程序的对应参数为 `--mixed-length-rounds 16 --mixed-context-capacity per-request`。`shared` 只统一容量，不共享请求 Context 或 K/V；不指定新策略时仍沿用此默认值。

本轮仍是小跨度、固定 embedding 前缀负载；不代表完整 HTTP 多问题混排、大容量跨度或长时间稳定性。设备剩余显存按全局口径记录，不能根据两组差值宣称节省了多少显存。没有新增性能 A/B，也没有据此采用候选。

## 完整 HTTP 长短问题混排

VAL-MM-CUDA-15 使用同一 JPEG 的两个完整问题，输入长度为 82/103，Context 容量分别为 90/111，每个请求生成 8 个词元，最终位置为 89/110。位置等于输入长度加 7，因为最后一个输出词元尚未再次送入 Decoder。两个问题分别为：

- `What is in the picture?`
- `Please describe what is visible in this image, including the main objects, their colors and spatial arrangement, in a clear and concise sentence.`

验收先独立构造两份完整 Prompt 的 CPU Decoder 参考，再让每个请求实际经过 JSON/Base64 解析、图文准备、双请求视觉执行、各自的 Prefill 和组批 Decode。参考复用此前验证过的视觉嵌入，因而是 CPU Decoder 对照，而非独立运行整条 CPU 视觉链路。两份参考输出分别为 `378,2443,2744,253,10059,2524,351,253` 和 `378,2443,314,253,10059,2524,14089,476`；序列不同，能够检查响应是否归属于正确的问题。

| 视觉路径 | 轮数 | 完成 / 释放 | 输出词元数 | Decode 工作区 | 报告字节 | 行指针表 |
| --- | --- | --- | --- | --- | --- | --- |
| ThreeStage | 16 | 32 / 32 | 256 | 1 | 1614336 | 5 |
| WarpSoftmax | 16 | 32 / 32 | 256 | 1 | 1614336 | 5 |

每轮两个请求并发进入进程内 HttpAdapter，下一轮交换普通 Completion 与 SSE 的问题归属。Completion 检查请求 ID 和完整参考词元；SSE 检查词元、步号、事件数量及停止事件。执行器最终释放前记录位置，观察记录自身不持有 Context。两条路径的全部轮次均通过位置、响应、释放和服务计数检查，原始结果见 [baseline16.txt](./http-questions/baseline16.txt)、[candidate16.txt](./http-questions/candidate16.txt)。

本组输入长度不同，Prefill 分别调用请求 Context，Packed Prefill 次数和工作区数均为 0；Decode 每轮实际执行 7 次双请求 Tensor Batch。缓存检查预先以两轮问题角色交换为一个热身周期，从第二轮开始固定报告字节和行指针表数量，后续轮次均未增长。这些指标沿用前文的局部工作区口径，不代表整个模型或请求 K/V 的显存。

复现使用多模态代码 README 的完整问题混排命令：设置 `MULTIMODAL_CUDA_SERVICE_ALTERNATE_QUESTION` 为第二个问题、`MULTIMODAL_CUDA_SERVICE_ROUNDS=16`、`MULTIMODAL_CUDA_GENERATION_TOKENS=8`，保持 batch 2、双端 `q8-warp`，依次选择 `three-stage` 和 `warp-softmax`。未设置第二问题的旧单轮、四词元命令也通过，保持一次 Packed Prefill 和三次 Decode，见 [legacy-single.txt](./http-questions/legacy-single.txt)。源码差异、新增验收辅助文件与输入、二进制校验值见 [source-snapshot.json](./http-questions/source-snapshot.json)、[assets.sha256](./http-questions/assets.sha256)。成功运行的标准错误仅含模型加载信息，未重复归档。

这组结果覆盖完整 HTTP 请求准备和响应适配，但没有建立 TCP socket；两个问题使用同一张图片和固定网格，且均未提前 EOS。不同图片、不同视觉网格、不同停止长度及长时间压力仍需各自建立负载。两条路径均通过不等于已定位早期偶发失败原因，也不构成性能 A/B；默认仍为 ThreeStage。

## 同网格不同图片的请求隔离

VAL-MM-CUDA-16 保持问题 `What is in the picture?` 相同，图片分别使用真实 JPEG 和仓库 `two_by_two.ppm`。两张原图分别解码后进入固定预处理，均形成 `32×32` Patch 网格和 64 行视觉嵌入。每个请求含一张图片，完整输入均为 82 个位置，Context 容量为 90，生成八词元后最终位置为 89。

参考先分别串行执行 CUDA 视觉流水线，再通过 CPU Decoder 生成序列。JPEG 的参考为 `378,2443,2744,253,10059,2524,351,253`，PPM 的参考为 `378,2443,3593,253,10574,284,7545,3969`。两份视觉参考在 `1e-3` 绝对误差下可区分，生成序列也不同；因此图片槽位或响应归属互换会被拒绝。候选对两图均另做三阶段视觉对照。这是串行 CUDA 视觉加 CPU Decoder 参考，不是独立的整条 CPU 视觉链路。

每轮通过进程内 HttpAdapter 发送两个 JSON/Base64 图片请求。准备器实际解码像素并执行视觉 batch=2，逐份核对批量视觉输出与对应串行参考的绝对误差不超过 `1e-3`，再构造独立语言 Context。每轮交换两张图片在普通 Completion/SSE 中的位置，检查完整词元、SSE 步号与事件数量、Context 最终位置和释放计数。

| 视觉路径 | 轮数 | 完成 / 释放 | 输出词元数 | Decode / Prefill 工作区 | 报告字节 | 行指针表 |
| --- | --- | --- | --- | --- | --- | --- |
| ThreeStage | 16 | 32 / 32 | 256 | 1 / 1 | 97183232 | 19 |
| WarpSoftmax | 16 | 32 / 32 | 256 | 1 / 1 | 97183232 | 19 |

两条路径全部通过，原始输出见 [baseline16.txt](./multi-image/baseline16.txt)、[candidate16.txt](./multi-image/candidate16.txt)。每条路径实际执行 16 次双请求 Packed Prefill 和 112 次双请求 Decode。两轮角色交换后，工作区报告字节与缓存表数量均保持不变；本次报告同时包含 Packed Prefill 工作区，因而高于上一节只有 Decode 工作区的变长问题负载，不能将差值解释为泄漏。请求 K/V、行指针表设备字节和整个模型仍不属于该字节口径。

复现使用多模态代码 README 的不同图片命令：`MULTIMODAL_CUDA_SERVICE_ALTERNATE_IMAGE=code/multimodal/tests/fixtures/two_by_two.ppm`、服务轮数 16、生成上限 8、batch 2、固定同一问题，双端 GEMV 为 `q8-warp`，分别选择两条视觉 Attention 路径。此模式与第二问题及前缀混长验收互斥。默认单图、单轮、四词元命令另行通过，见 [legacy-single.txt](./multi-image/legacy-single.txt)。源码差异及输入、二进制校验值见 [source-snapshot.json](./multi-image/source-snapshot.json)、[assets.sha256](./multi-image/assets.sha256)。

建设中的首轮检查在服务请求开始前报告 `CudaTensor D2H byte count mismatch`，记录见 [initial-baseline4-stderr.txt](./multi-image/initial-baseline4-stderr.txt)。原因是验收新增参考读取了已移入统一嵌入的原视觉容器；改为从统一序列提取视觉片段后，才运行上表两组新样本，保留首次失败记录。另以[匹配器小测试](./multi-image/matcher-test.cpp)检查视觉容差、错配、NaN/Infinity，以及 SSE 乱序、额外事件和错误词元，共九项通过；错误参数也在模型执行前被拒绝。

本组只增加同网格不同图片的正确性与短期复用证据。单请求多图片、不同预处理网格、真实 TCP、不同提前停止长度及长时间压力仍需独立负载；没有新增性能 A/B，默认 Attention 保持 ThreeStage。

## 复现与资产

```bash
CUDA_HOME=/usr/local/cuda-12.8 \
CHAPTER09_SMOLVLM_ATTENTION_RESULT_DIR=/tmp/cpp-llm-smolvlm-attention-new-run \
bash code/chapter09_performance/scripts/run_cuda_smolvlm_attention_ab.sh
```

结果目录必须为空。默认稳定性轮数为四，可用 `CHAPTER09_SMOLVLM_ATTENTION_STABILITY_ROUNDS=2..16` 调整；计时轮数和 batch 分别由 `CHAPTER09_SMOLVLM_ATTENTION_ROUNDS`、`CHAPTER09_SMOLVLM_ATTENTION_BATCHES` 控制。更换输入后另起结果目录，首次失败停止，不用成功重跑覆盖现场。

代码版本见 [revision.txt](./revision.txt)，模型执行代码差异见 [source-diff.json](./source-diff.json)，实验驱动源码见 [driver-source.json](./driver-source.json)。环境、二进制与输入分别见 [metadata.txt](./metadata.txt)、[gpu.csv](./gpu.csv)、[nvcc.txt](./nvcc.txt)、[device-code.txt](./device-code.txt)、[executable.sha256](./executable.sha256)、[assets.sha256](./assets.sha256)。成功的标准错误输出仅含模型加载信息，未列入此归档；原始临时结果仍保留在本机结果目录。
