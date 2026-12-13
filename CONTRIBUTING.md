# 贡献指南

这份指南帮助学习者和开发者选择贡献任务、验证修改并提交结果。学习与运行项目见 [USAGE.md](USAGE.md)。

## 可以贡献什么

| 方向 | 适合的修改 |
| --- | --- |
| 教程正文 | 解释、公式、图表或代码跳转 |
| CPU 代码 | 实现、测试、构建脚本或章节示例 |
| CUDA 与多模态 | 设备资源、计算核、数值对照或输入处理 |
| 生成、调度与服务 | 请求状态、缓存、批处理、流式输出或协议适配 |
| 性能实验 | 负载、指标、原始结果或基线/候选对照 |
| 框架对照 | 成熟框架的实现位置和工程差异 |

正文在 `source/`，实现和测试在 `code/`，练习在 `exercises/`；跨章自动化见 [`scripts/README.md`](scripts/README.md)。首次贡献可从一处解释、一条报错或一个失败用例开始。

## 第一次贡献

1. 用 `git status --short` 确认工作区，找到问题对应的正文、代码或测试。
2. 完成范围明确的修改，同步受影响的说明、图片与测试。
3. 先运行局部测试，再按下表选择全局检查。
4. 用 `git diff --check` 和 `git diff` 检查改动，提交时说明问题、修改与验证结果。

## 选择验证命令

文档和全仓检查需要 Node.js 与 npm；版本以 [CI 配置](.github/workflows/ci.yml)为准，首次运行先安装依赖：

```bash
npm ci
```

根据修改范围选择命令，跨范围修改合并所需检查。CI 执行文档构建、默认 CPU 回归与 Release 验收；真实模型、GPU、HTTP 回环和性能实验另附本地结果。

| 修改范围 | 必须运行 |
| --- | --- |
| Markdown、SVG、导航或链接 | `npm run docs:check-structure`、`npm run docs:check-reference`、`npm run docs:check-links` |
| 跨章脚本目录或稳定入口 | `npm run test:check-script-catalog`、`npm run test:regression` |
| 章节 C++ 代码 | 对应章节 `run.sh`、`npm run code:check-headers`、`npm run test:regression` |
| Foundation 练习 | `bash exercises/foundation/run_all.sh`、`npm run test:regression` |
| 引擎集成 / `ServiceCore` | 对应 CTest 或 `bash code/engine/scripts/run.sh`、`npm run test:regression` |
| CUDA 后端或计算核 | `bash code/cuda/scripts/run.sh`，记录 GPU、驱动和 CUDA 版本 |
| 真实 CUDA 运行时或服务 | CUDA 算子、受影响模型的 Runtime 与 Serving 验证；命令见[引擎代码说明](code/engine/README.md#运行与验证) |
| 多模态 | `bash code/multimodal/scripts/run.sh`；修改 CUDA 目标时再运行 `bash code/multimodal/scripts/run_cuda.sh`，受影响的真实模型入口见[多模态代码说明](code/multimodal/README.md#运行) |
| 测试注册或公共接口约定 | `npm run test:check-contracts`、`npm run test:release-contracts` |
| 发布或大范围重构 | 全部文档检查、`npm run test:regression`、`npm run test:release-contracts` |

`test:regression` 检查默认 CPU 路径，包含模型能力登记和 Foundation 个人答案验收机制；`test:release-contracts` 在全新 Release 构建中检查测试登记和跨章接口。模型与设备能力声明仍需对应的真实运行结果。

准备好 TinyLlama、llama.cpp 和 CUDA 后，修改真实 CUDA 接入可按以下顺序验证；`CUDA_HOME` 按本机路径设置：

```bash
export CUDA_HOME=/usr/local/cuda-12.8
bash code/cuda/scripts/run.sh
bash code/engine/scripts/run_real_cuda_runtime.sh
bash code/engine/scripts/run_real_cuda_serving.sh
```

其他模型按[能力表](source/reference/model_support.md)选择对应脚本，CPU/CUDA 支持范围以各模型登记为准。

<a id="基本要求"></a>

## 结果与提交

- 代码使用 C++17，沿用现有 CMake 目标、命名与文件头；公共接口说明形状、数据类型、所有权、输出语义和失败行为。默认 CPU 路径保持不依赖外部模型、网络、Python、CUDA 或外部 BLAS。
- 优化保留独立参考实现或固定结果。正确性记录输入、参考值来源、容差与比较方法；GPU 结果区分编译、数值和设备运行，框架结论注明来源、版本与核验日期。
- 性能结果记录硬件、编译器、构建类型、线程数、模型、上下文长度、批量大小、预热与重复次数。原始结果放入对应 `results/`，入口登记到[实验资产表](source/reference/experiment_assets.md)。
- 正文先解释学习问题与数据流，再连接源码；同一事实维护一处，其他位置用链接。详细要求见[写作规则](source/maintenance/tutorial_writing_guidelines.md)与[代码质量规则](source/maintenance/code_quality_guidelines.md)，调整章节边界时再查[维护规则](source/maintenance/README.md)。
- 提交只包含源码、文档和需要的验证资产，模型权重、缓存与构建产物留在本地。按职责拆分提交，并在 Pull Request 中列出实际执行、跳过或受阻的验证及结果。
