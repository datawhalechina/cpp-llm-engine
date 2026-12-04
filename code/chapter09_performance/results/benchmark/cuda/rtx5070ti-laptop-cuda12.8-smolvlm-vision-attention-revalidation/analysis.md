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

本负载的请求 Context 容量统一为最大输入长度加生成预算，即 86；改变的是实际位置和可见 K/V 长度，尚未覆盖不同 Context 容量的混合分配。

| 视觉路径 | 轮数 | 接收 / 正常完成 / 取消 / 释放 | Decode 工作区 | 报告字节 | 行指针表 |
| --- | --- | --- | --- | --- | --- |
| ThreeStage | 16 | 48 / 32 / 16 / 48 | 2 | 2454272 | 10 |
| WarpSoftmax | 16 | 48 / 32 / 16 / 48 | 2 | 2454272 | 10 |

两组均通过 CPU 参考词元、取消前缀、位置、执行器实际释放和服务计数检查。每组首轮覆盖全部工作区形状后，报告字节和缓存行指针表数量在后续轮次均未增长。原始结果见 [baseline16.txt](./mixed-length/baseline16.txt)、[candidate16.txt](./mixed-length/candidate16.txt)；更早四轮检查单独保存在 [initial-baseline4.txt](./mixed-length/initial-baseline4.txt)，不重复计入上表。

报告字节沿用模型工作区的现有 `device_bytes()` 口径，不包含请求 K/V、缓存行指针表自身设备字节或整个模型显存。`cudaMemGetInfo` 在同步后采样，记录的是设备全局剩余内存，实际出现波动，不作为局部泄漏的精确判据。设备代码为原生 `sm_120`；源码与二进制、输入校验值见 [source-snapshot.json](./mixed-length/source-snapshot.json)、[assets.sha256](./mixed-length/assets.sha256)。

复现时，在多模态 `mixed-service` 命令前设置 `MULTIMODAL_CUDA_MIXED_LENGTH_ROUNDS=16`，生成上限保持默认 4，视觉路径分别为 `three-stage` 和 `warp-softmax`，双端 GEMV 均为 `q8-warp`。直接执行程序的选项为 `--mixed-length-rounds 16`，结束时要求 `mixed_cuda_embeddings_match: true` 和 `cpu_cuda_match: true`。

这证明当前固定前缀负载下的执行层最小闭环，不是三个完整自然语言问题的 HTTP 混排，也不是较大长度跨度、不同视觉网格或长时间运行。取消由测试控制器主动发起，不是自然 EOS。无新增性能 A/B，默认 Attention 保持不变。

## 复现与资产

```bash
CUDA_HOME=/usr/local/cuda-12.8 \
CHAPTER09_SMOLVLM_ATTENTION_RESULT_DIR=/tmp/cpp-llm-smolvlm-attention-new-run \
bash code/chapter09_performance/scripts/run_cuda_smolvlm_attention_ab.sh
```

结果目录必须为空。默认稳定性轮数为四，可用 `CHAPTER09_SMOLVLM_ATTENTION_STABILITY_ROUNDS=2..16` 调整；计时轮数和 batch 分别由 `CHAPTER09_SMOLVLM_ATTENTION_ROUNDS`、`CHAPTER09_SMOLVLM_ATTENTION_BATCHES` 控制。更换输入后另起结果目录，首次失败停止，不用成功重跑覆盖现场。

代码版本见 [revision.txt](./revision.txt)，模型执行代码差异见 [source-diff.json](./source-diff.json)，实验驱动源码见 [driver-source.json](./driver-source.json)。环境、二进制与输入分别见 [metadata.txt](./metadata.txt)、[gpu.csv](./gpu.csv)、[nvcc.txt](./nvcc.txt)、[device-code.txt](./device-code.txt)、[executable.sha256](./executable.sha256)、[assets.sha256](./assets.sha256)。成功的标准错误输出仅含模型加载信息，未列入此归档；原始临时结果仍保留在本机结果目录。
