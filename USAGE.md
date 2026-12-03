# 使用说明

这份文档帮助学习者选择路线、运行代码并判断学习结果。项目介绍见 [README.md](README.md)，参与修改见 [CONTRIBUTING.md](CONTRIBUTING.md)。

## 最短学习路径

先确认 CMake 3.20+、C++17 编译器和 Git 可用：

```bash
cmake --version
c++ --version
git --version
```

基础不足时，先按需完成 [Foundation](source/foundation/intro.md) 中的 C++、CMake 或 CTest 练习。随后按以下顺序学习：

1. 运行 `bash code/chapter00_quickstart/run.sh`，确认 C++、CMake 和仓库入口可用。
2. 按 [Chapter00](source/chapter00_quickstart/intro.md) 准备 llama.cpp 与 TinyLlama，运行 `bash code/chapter00_quickstart/run_real_inference.sh` 建立真实推理基线。
3. 运行 `bash code/chapter01_tensor_loader/run.sh`，开始教程自己的 C++ 模型加载实现。
4. 按 Chapter02–10 完成 CPU 主线；需要按阶段产物推进时，使用 [CPU 六任务学习计划](source/guides/cpu_learning_plan.md)。
5. 完成 CPU 主线后，再选择 CUDA 或多模态扩展。

## 选择学习路线

CPU 主线按“原理与小尺寸验证 → 组件协作 → 真实模型接入”推进。各章使用具体阶段名称说明学习顺序：张量和算子章节先建立可复用基础，生成、缓存和服务章节再连接真实模型。GPU 与多模态是在已有接口上的扩展，可以组合学习：

```text
原理与小尺寸验证 → 组件协作 → 真实模型接入
                              ├→ GPU 执行扩展（G）
                              └→ 多模态输入扩展（M）
```

| 路线 | 学习内容 | 建议起点 | 完成标志 |
| --- | --- | --- | --- |
| CPU 主线 | 从模型输入到单机推理服务 | [CPU 六任务学习计划](source/guides/cpu_learning_plan.md) | 默认回归通过，能解释加载、执行、生成、调度和服务的对象关系 |
| GPU 扩展 | 将算子、工作区和 K/V 存储迁移到 CUDA | [GPU 六任务学习计划](source/guides/gpu_learning_plan.md) | CPU/CUDA 数值对照和真实设备测试通过 |
| 多模态扩展 | 增加图片预处理、视觉编码器和投影层 | [多模态扩展教程](source/extensions/multimodal/intro.md) | 图片形成嵌入序列并进入现有语言模型运行时 |

小尺寸测试帮助理解公式和对象关系，组件测试检查接口协作，真实模型验证再检查权重、分词器和请求状态。各章按职责覆盖其中适用的阶段，学习顺序以章内导读为准。只学习执行核心时可先完成 Chapter00–06，继续学习缓存、调度和服务时再进入 Chapter07–10。

Chapter09 的性能 A/B 实验比较同一负载下的基线与候选实现，称为“基线/候选对照”。GPU 扩展改变设备执行，多模态扩展增加输入处理，两者都沿用已有请求与服务语义。

## 章节与运行入口

| 模块 | 学习产物 | 运行入口 |
| --- | --- | --- |
| Foundation | C++、构建、测试、数值证据、性能测量和 CUDA 前置能力 | `bash exercises/foundation/run_all.sh` |
| Chapter00 | 工具链检查与 TinyLlama 真实推理基线 | `bash code/chapter00_quickstart/run.sh` |
| Chapter01 | 分词器、模型元数据、权重与模型对象 | `bash code/chapter01_tensor_loader/run.sh` |
| Chapter02 | 共享存储的张量视图 | `bash code/chapter02_tensor_ops/scripts/run.sh` |
| Chapter03 | 可验证的 CPU 矩阵乘法后端 | `bash code/chapter03_matmul/scripts/run.sh` |
| Chapter04 | 注意力、前馈网络与单层解码器 | `bash code/chapter04_attention/scripts/run.sh` |
| Chapter05 | Q2_K/Q3_K/Q4_K/Q5/Q6_K/Q8_0/IQ4_NL 量化线性层 | `bash code/chapter05_quantization/scripts/run.sh` |
| Chapter06 | 预填充、逐词元解码、采样与流式输出 | `bash code/chapter06_generation/scripts/run.sh` |
| Chapter07 | 块表、分页 K/V 与缓存事务 | `bash code/chapter07_kv_cache/scripts/run.sh` |
| Chapter08 | 调度器、连续批处理与张量批次 | `bash code/chapter08_scheduling/scripts/run.sh` |
| Chapter09 | 性能基准、性能剖析与证据 | `bash code/chapter09_performance/scripts/run.sh` |
| Chapter10 | 服务核心、HTTP/SSE 与指标 | `bash code/chapter10_serving/scripts/run.sh` |

每章先读 `intro.md` 和正文，再从 `code/<chapter>/README.md` 进入实现、测试和运行脚本。

## 修改运行参数

示例程序和性能基准使用命令行参数改变请求、实验负载或已编译实现。先通过对应脚本完成构建，再在代码 README 中找到可执行程序和参数说明。

| 参数类型 | 示例 | 改变内容 |
| --- | --- | --- |
| 请求参数 | `--prompt`、`--max-new-tokens` | 单次生成输入与停止条件 |
| 负载参数 | `--batch`、`--iterations` | 性能基准的规模和采样次数 |
| 实现参数 | `--attention-path three-stage` | 从已编译且通过正确性验证的实现中选择一条 |

```bash
code/engine/build/cpp_llm_engine_demo \
  --prompt "hello" --max-new-tokens 4

/tmp/cpp-llm-chapter09-cuda-attention-build/real_tinyllama_cuda_attention_benchmark \
  llama.cpp/models/tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf \
  --attention-path fused-online
```

CMake 选项决定编译哪些后端，运行参数从已编译能力中选择执行路径。实验编号和结果目录只保存证据，计算核由实现参数选择；未知参数会打印用法并退出。

## 可选扩展

| 扩展 | 入口 | 当前范围 |
| --- | --- | --- |
| CUDA 后端 | `CUDA_HOME=/usr/local/cuda-12.8 bash code/cuda/scripts/run.sh` | 设备资源、量化线性层、K/V、GQA、MLA、解码器和 MoE 数据面 |
| 真实模型集成 | [`code/engine/README.md`](code/engine/README.md) | TinyLlama、Qwen3、Qwen1.5-MoE 与 DeepSeek-V2-Lite 的分阶段入口 |
| 多模态 CPU | `bash code/multimodal/scripts/run.sh` | SmolVLM 输入、12 层视觉编码器、投影层及图文嵌入交接 |
| 多模态 CUDA 组件 | `CUDA_HOME=/usr/local/cuda-12.8 bash code/multimodal/scripts/run_cuda.sh` | 合成 Patch/Position、单个 SigLIP 编码块与投影层的 CPU/CUDA 对照 |
| 多模态真实 CUDA 编码块 | `CUDA_HOME=/usr/local/cuda-12.8 bash code/multimodal/scripts/run_cuda_real_block.sh` | 真实 mmproj Q8_0 第 0 编码块与 CPU 参考实现一致 |
| 多模态真实 CUDA 编码器 | `CUDA_HOME=/usr/local/cuda-12.8 bash code/multimodal/scripts/run_cuda_real_encoder.sh` | 真实 mmproj 12 层 Q8_0 编码器与 CPU 参考实现一致 |
| 多模态真实图片 CUDA 流水线 | `CUDA_HOME=/usr/local/cuda-12.8 bash code/multimodal/scripts/run_cuda_real_pipeline.sh` | 快速窗口或完整 tile 在设备端完成 Patch/Position、12 层编码器与投影层 |
| 多模态 CUDA 图文生成 | `CUDA_HOME=/usr/local/cuda-12.8 bash code/multimodal/scripts/run_cuda_smolvlm_context.sh ... mixed-prompt` | 真实分词器、完整视觉 tile、32 层图文预填充与四词元生成通过 CPU/CUDA 对照 |
| 多模态 CUDA 服务 | `CUDA_HOME=/usr/local/cuda-12.8 bash code/multimodal/scripts/run_cuda_smolvlm_context.sh ... mixed-service` | 每请求独立 CUDA Context、同步 Completion、SSE 和终态资源释放 |

修改 CUDA 后端、真实 CUDA 模型/Context 或服务接入后，依次运行纵向验收：

```bash
CUDA_HOME=/usr/local/cuda-12.8 bash code/cuda/scripts/run.sh
bash code/engine/scripts/run_real_cuda_runtime.sh
bash code/engine/scripts/run_real_cuda_serving.sh
```

上面的三条引擎命令以 TinyLlama 展示默认 CUDA 纵向验收。Qwen3、Qwen1.5-MoE、DeepSeek-V2-Lite 和 SmolVLM 使用各自登记的脚本，因为它们包含不同的架构配置与权重路径。分阶段能力和最小入口见[模型能力与扩展顺序](source/reference/model_support.md)，完整命令与成功条件见 [`code/engine/README.md`](code/engine/README.md) 和 [`code/multimodal/README.md`](code/multimodal/README.md)；环境准备见 [CUDA 指南](source/guides/setup_cuda.md)。

## 判断验证结果

章节学习直接运行对应 `run.sh`。需要检查全仓代码、文档和发布规则时，再安装 Node.js 与 npm 依赖：

```bash
npm ci
npm run test:check-model-capabilities
npm run test:regression
npm run test:release-contracts
npm run docs:check-links
```

| 层级 | 入口 | 能够证明什么 |
| --- | --- | --- |
| 章节测试 | 对应章节 `run.sh` | 当前章节可以独立构建并通过测试 |
| 默认回归 | `npm run test:regression` | 无外部模型、网络和 GPU 时，主线资产与代码没有退化 |
| 模型能力登记 | `npm run test:check-model-capabilities` | 能力状态、真实入口和证据路径保持一致；不执行可选模型或 GPU |
| 发布验收 | `npm run test:release-contracts` | 全新 Release 构建中的测试登记、label 和跨章接口约定成立 |
| 文档检查 | `npm run docs:check-links` | 链接有效且 VitePress 站点可以完整构建 |
| 真实环境 | 引擎集成、CUDA 或多模态对应脚本 | 指定模型、设备或输入路径真实运行通过 |

性能基准比较固定环境和负载下的表现，正确性由独立测试和数值门禁保证。实验条件与结果入口见[实验资产表](source/reference/experiment_assets.md)。

## 阅读代码的方法

1. 从章节 `intro.md` 确认上游输入、本章处理和下游输出。
2. 在正文中理解数据形状、公式、状态变化和设计理由。
3. 用 `code/<chapter>/README.md` 找到实现文件、测试和运行入口。
4. 先运行测试，再修改实现；优化时保留 CPU 参考实现或基准结果。
5. 最后阅读框架对照，理解教学实现如何扩展到成熟系统。

阅读具体实现时，同时追踪三条线：

| 观察线 | 主要章节 | 需要回答的问题 |
| --- | --- | --- |
| 数据 | Chapter01–02、04、06–07 | 数据是什么形状、由谁持有、怎样随请求增长 |
| 算子 | Chapter03–05、CUDA | 一次计算做什么，由哪个 CPU/GPU 后端执行 |
| 系统 | Chapter00、06–10 | 请求怎样推进、测量、回收并通过服务输出 |

术语不明确时查[术语表](source/reference/glossary.md)，推导不明确时查[公式表](source/reference/formulas.md)，追踪跨章对象时查[系统与执行架构](source/reference/architecture.md)。运行失败时先执行对应章节的 `run.sh`；Chapter00 环境和模型问题见[排错页](source/chapter00_quickstart/05_troubleshooting.md)。
