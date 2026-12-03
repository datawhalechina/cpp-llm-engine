# 09.6 从阶段瓶颈到流水线优化

流水线把一次请求拆成前后相接的阶段。多模态请求通常依次经过图片解析、预处理、视觉编码、嵌入组装、语言 Prefill 和 Decode。优化流水线的目标不是让每个局部函数都更快，而是减少关键路径上的等待、重复搬运和细碎提交。

## 先画出阶段与数据边界

先为每个阶段记录输入、输出、执行设备和同步点，再决定怎样组批或重叠。下面的表格以 SmolVLM 服务为例：

| 阶段 | 主要设备 | 适合合并的维度 | 必须保持的边界 |
| --- | --- | --- | --- |
| 图片解析与预处理 | CPU | 相同尺寸或网格的图片 | 请求身份、图片顺序 |
| Vision Encoder | GPU | 图片词元行、相同网格请求 | 每张图片的 Attention 范围 |
| 嵌入组装 | CPU 或 GPU | 连续文本行与视觉行 | Prompt 中的占位位置 |
| 语言 Prefill | GPU | 等长请求的词元行 | 每请求 Context 与 K/V |
| Decode | GPU | 同一步的活跃请求 | 位置、采样状态和终态 |

请求 batch、词元 batch 和计算核内部 tile 是三个不同层次。请求 batch 表示一次处理多少个独立请求；词元 batch 表示一个算子同时处理多少行隐藏状态；tile 是计算核内部每个线程块或 Warp 负责的局部区域。调整其中一层时，应在实验记录中明确实际改变的是哪一层。

本节常用的内存术语如下：

| 术语 | 含义 |
| --- | --- |
| H2D | 从主机内存复制到设备内存 |
| D2D | 在设备内存之间复制 |
| 可分页主机内存（Pageable Memory） | 操作系统可以换页的普通主机内存；异步设备传输可能先经过暂存缓冲区 |
| 固定页主机内存（Pinned Memory） | 页不会被操作系统换出的主机内存，适合异步 Host/Device 传输 |
| 暂存（staging） | 先复制到中间缓冲区，再完成目标传输 |
| 环形缓冲区（ring buffer） | 循环复用多个槽位，并用完成事件保护尚未结束的槽位 |
| 计算分块（tile） | 一个线程块或 Warp 负责的局部数据区域 |

## 找到流水线为什么等待

常见阻塞来自四类原因：

| 现象 | 优先检查 | 常见处理 |
| --- | --- | --- |
| 每次请求反复分配临时 Tensor | `cudaMalloc/cudaFree` 次数、工作区重建计数 | 按 shape 建立持久化 workspace |
| 大量数 KB 的设备间复制 | D2D 次数、平均复制大小、行打包代码 | 用连续布局或批量复制 Kernel 合并小拷贝 |
| `cudaMemcpyAsync` 在 Host 侧耗时很长 | 内存类型、隐式 staging、同步位置 | 使用生命周期正确的 pinned buffer，或缓存设备元数据 |
| GPU 空闲而请求仍在等待 | CPU 预处理、队列、同步点和 stream 时间线 | 分离准备与执行，建立有界队列和阶段重叠 |

“异步 API”不等于流水线已经异步。普通 pageable Host 内存可能触发 staging；复用 pinned buffer 时，如果 CPU 在传输完成前覆盖内容，也会破坏正确性。元数据长期不变时，优先把它上传一次并在设备端复用；输入持续变化时，再使用具有明确槽位和完成事件的 pinned ring buffer。

一次看似同步的 H2D 调用，也不自动建立另一个非阻塞流的读取依赖。CUDA 的普通主机内存可能先进入暂存区，函数返回时设备 DMA 尚未结束；具体语义见 [CUDA API 同步行为](https://docs.nvidia.com/cuda/archive/12.5.0/cuda-runtime-api/api-sync-behavior.html)。例如持久化行指针表应在所属执行流上传，再由同一流启动行收集；上传期间的主机数组也必须由缓存持有。这样既减少重复建表，又明确了“上传完成后才能读取”的顺序。

## 用持久化资源减少重复工作

持久化 workspace 按稳定 shape 保存中间 Tensor、指针表和批执行缓冲区。它解决的是重复分配与重复建表，不负责跨请求共享可变状态。

```text
首次遇到 shape
  -> 分配 workspace
  -> 建立设备元数据
  -> 执行

后续相同 shape
  -> 复用 workspace 与设备元数据
  -> 执行
```

请求自己的 K/V Cache、当前位置和采样历史仍保持独立。共享资源必须是只读权重，或由批执行器独占使用的临时区；不能因为进入同一 batch 就让请求读取彼此的上下文。

## 合并小拷贝时同时检查 API 与 Kernel

逐行 `cudaMemcpyAsync` 容易产生数千次主机提交。把它改成一个设备端行收集 Kernel 后，应同时观察三组数据：

1. D2D 次数和总字节是否下降。
2. H2D 元数据上传或 Kernel launch 是否成为新开销。
3. Prefill、Decode 与端到端时间是否改善。

SmolVLM Packed Prefill 的首轮分析正体现了这一过程。阶段指标先把问题定位到语言 Prefill；Nsight 再显示逐行拆装产生大量 D2D。批量行复制显著降低 D2D 次数后，普通 Host 指针表上传又暴露出隐式等待，因此下一步是缓存稳定的设备指针表，而不是继续调整 Attention。热点会随优化迁移，必须重新剖析。

## 决定是否进行阶段重叠

阶段重叠适合输入相互独立、资源可以隔离的工作。例如 CPU 准备下一批图片时，GPU 可以执行当前批的视觉编码。重叠前先确认：

- 队列有容量上限，压力可以向入口传播。
- Host 缓冲区和设备 workspace 在任务完成前不会被复用。
- CUDA Event 或任务终态能够证明资源何时可回收。
- 取消和失败会释放队列项、缓存块与请求 Context。

如果单个设备计算核已经占满 GPU，增加 stream 不一定提高吞吐；如果等待来自 Host staging 或频繁同步，先修复数据生命周期通常更有效。

## 验证顺序

流水线优化按以下顺序验收：

1. 固定模型、图片、文本长度、请求 batch 和生成长度。
2. 用阶段矩阵定位变化发生在哪个阶段。
3. 用 Nsight Systems 检查 API、内存活动和 Kernel 时间线。
4. 修改一个变量，并通过 CPU/CUDA 结果、词元、请求终态和资源释放检查。
5. 重新采集原因指标，确认热点按预期变化。
6. 进入 `09.7` 的反向顺序配对 A/B，决定保留、回退或继续实验。

CPU 学习者可以先完成 [`FQ23 内存流水线`](https://github.com/datawhalechina/cpp-llm-engine/blob/main/exercises/foundation/problems/fq23_memory_pipeline/README.md)：比较逐行临时缓冲与持久化工作区，记录分配次数、传输次数、字节数和额外峰值内存。再用 [`FQ21 配对性能实验`](https://github.com/datawhalechina/cpp-llm-engine/blob/main/exercises/foundation/problems/fq21_paired_benchmark/README.md) 检查墙钟收益。两道练习不需要 GPU，并与本节的正确性、原因指标和 A/B 顺序一致。

代码入口见 <a href="https://github.com/datawhalechina/cpp-llm-engine/blob/main/code/chapter09_performance/scripts/run_cuda_smolvlm_pipeline_matrix.sh"><code>阶段矩阵</code></a> 与 <a href="https://github.com/datawhalechina/cpp-llm-engine/blob/main/code/chapter09_performance/scripts/run_cuda_smolvlm_pipeline_profile.sh"><code>Nsight 流水线剖析</code></a>。阶段矩阵会同时保存逐轮样本和按负载聚合的均值、单请求端到端时间与视觉阶段占比。

当前归档实验将请求 batch 固定为 `1/2/4`、问题文本重复次数固定为 `1/4`。视觉阶段占端到端时间约 `72%～79%`；batch 1/4 的 Nsight Systems 结果中，视觉与语言路径共用的 Q8_0 量化 GEMV 占计算核时间约 `74%/82%`。batch 4 的设备行打包、解包计算核合计约 `1.64 ms`，因此继续优化控制层搬运不能解释主要耗时。定位样本和剖析摘要见 [EXP-MM-CUDA-02](../../reference/experiment_assets.md#exp-mm-cuda-02)。

Q8_0 每个量化块只有 32 个元素。旧内核使用 256 个线程处理一个输出行，每轮只有首个 Warp 解码当前块，其余 Warp 主要等待归约。候选内核改用一个 Warp 覆盖一个块，并让 `1/2/4/8` 行输入共享解码后的权重。微基准先确认 batch 1/2/4/8 全部改善；真实 SmolVLM 再用 batch 1/2/4、两轮反向顺序配对，视觉阶段分别降至基线的 `42.8%/55.5%/51.7%`，端到端降至 `56.8%/64.0%/61.3%`。词元、请求隔离和终态释放均一致，因此视觉入口采用单 Warp 路径，原 `adaptive` 路径保留为回归基线。

优化后 batch 4 的计算核时间不再由一个通用 Q8_0 内核独占：视觉单 Warp Q8_0 占 `36.2%`，语言 Context 的通用 Q8_0 占 `29.9%`，视觉 Score/Softmax/Value 合计约 `32.2%`。热点迁移说明候选按设计生效；后续若继续优化，应分别评估视觉 Attention 和语言 Q8_0，而不是继续压缩已低于毫秒级的行调度。完整证据见 [EXP-MM-CUDA-03](../../reference/experiment_assets.md#exp-mm-cuda-03)。

语言 Q8_0 的对照固定视觉实现，只改变语言计算核。这里需要同时配置每个请求的 Context 和批处理工作区：串行 Prefill 使用前者，Packed Prefill 与批量 Decode 使用后者。若只切换一处，得到的就是混合配置，无法回答完整语言路径是否改善。运行入口提供独立的 `--vision-gemv` 和 `--language-gemv`，结果分别记录两个选择。

还应检查单向量与批量接口是否真正使用同一个选择。首轮语言候选剖析中，batch 1 的最后一次 LM Head 仍出现通用 Q8_0 内核：单向量 `quantized_linear()` 没有把 Context 的路径传给后端，而批量接口已经传入。修复后让单向量走带路径参数的 `batch=1` 后端调用，再补 CPU 对照并重新采样。这个例子中，正确性测试负责检查结果，Nsight 则帮助确认实现选择是否完整生效。

重新采集的 batch 1/2/4 配对中，语言 Prefill 均值降至基线的 `35.0%/51.0%/44.4%`，Decode 降至 `26.4%/50.3%/60.9%`，端到端降至 `75.0%/82.4%/81.3%`。优化后 batch 1/4 的服务时间线里通用 Q8_0 GEMV 已消失，视觉 Attention 的 Score/Softmax/Value 合计占计算核时间约 `52.1%/39.8%`。因此 SmolVLM 入口采用语言单 Warp 路径，并保留 `adaptive` 基线；下一候选是视觉 Attention。固定图片、四词元输出和本机设备的证据见 [EXP-MM-CUDA-04](../../reference/experiment_assets.md#exp-mm-cuda-04)。
