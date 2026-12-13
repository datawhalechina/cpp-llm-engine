# 使用说明

从这里选择学习路线、找到正文与代码、运行示例并核对结果。项目介绍见 [README.md](README.md)，参与修改见 [CONTRIBUTING.md](CONTRIBUTING.md)。

## 选择学习路线

| 路线 | 学习内容 | 学习计划 |
| --- | --- | --- |
| CPU 主线 | 从模型加载、生成到单机推理服务 | [CPU 六任务](source/guides/cpu_learning_plan.md) |
| GPU 扩展 | 将已理解的算子、工作区和 K/V 存储迁移到 CUDA | [GPU 六任务](source/guides/gpu_learning_plan.md) |
| 多模态扩展 | 用图片预处理、视觉编码器和投影层扩展语言模型输入 | [多模态学习计划](source/guides/multimodal_learning_plan.md) |

首次学习沿 TinyLlama 的 CPU 主线推进。理解张量、算子和解码器后，可以结合对应章节学习 GPU；多模态则在语言模型输入前增加视觉处理，可与 CPU 或 CUDA 路线组合。Chapter00–06 形成单请求生成路径，Chapter07–10 继续学习缓存、调度、测量与服务。

## 最短学习路径

使用 Linux/WSL2、C++17 编译器、CMake 3.20+、Git 和 Bash。安装与版本检查见 [Chapter00 环境准备](source/chapter00_quickstart/01_environment_and_build.md)；基础知识按需补充 [Foundation](source/foundation/intro.md)。以下命令均从仓库根目录执行。

1. 运行 `bash code/chapter00_quickstart/run.sh`，确认构建环境与仓库入口可用。
2. 按 Chapter00 [构建 llama.cpp](source/chapter00_quickstart/01_environment_and_build.md#构建-llama-cpp)、[准备 TinyLlama](source/chapter00_quickstart/02_model_preparation.md)，再运行 `bash code/chapter00_quickstart/run_real_inference.sh` 观察真实生成。
3. 从 Chapter01 起，先读各章正文，再用下表进入代码、运行示例与测试。

## 章节与运行入口

| 章节正文 | 代码说明 | 默认运行入口 |
| --- | --- | --- |
| [Foundation：基础准备](source/foundation/intro.md) | [题库说明](exercises/foundation/README.md) | `bash exercises/foundation/solve.sh fq06` |
| [Chapter00：真实推理基线](source/chapter00_quickstart/README.md) | [代码说明](code/chapter00_quickstart/README.md) | `bash code/chapter00_quickstart/run.sh` |
| [Chapter01：模型加载与分词器](source/chapter01_tensor_loader/README.md) | [代码说明](code/chapter01_tensor_loader/README.md) | `bash code/chapter01_tensor_loader/run.sh` |
| [Chapter02：张量与内存](source/chapter02_tensor_ops/README.md) | [代码说明](code/chapter02_tensor_ops/README.md) | `bash code/chapter02_tensor_ops/scripts/run.sh` |
| [Chapter03：算子与计算后端](source/chapter03_matmul/README.md) | [代码说明](code/chapter03_matmul/README.md) | `bash code/chapter03_matmul/scripts/run.sh` |
| [Chapter04：注意力与解码器](source/chapter04_attention/README.md) | [代码说明](code/chapter04_attention/README.md) | `bash code/chapter04_attention/scripts/run.sh` |
| [Chapter05：量化线性层](source/chapter05_quantization/README.md) | [代码说明](code/chapter05_quantization/README.md) | `bash code/chapter05_quantization/scripts/run.sh` |
| [Chapter06：生成运行时](source/chapter06_generation/README.md) | [代码说明](code/chapter06_generation/README.md) | `bash code/chapter06_generation/scripts/run.sh` |
| [Chapter07：分页缓存与共享前缀](source/chapter07_kv_cache/README.md) | [代码说明](code/chapter07_kv_cache/README.md) | `bash code/chapter07_kv_cache/scripts/run.sh` |
| [Chapter08：调度与批处理](source/chapter08_scheduling/README.md) | [代码说明](code/chapter08_scheduling/README.md) | `bash code/chapter08_scheduling/scripts/run.sh` |
| [Chapter09：性能测量与优化](source/chapter09_performance/README.md) | [代码说明](code/chapter09_performance/README.md) | `bash code/chapter09_performance/scripts/run.sh` |
| [Chapter10：HTTP/SSE 服务](source/chapter10_serving/README.md) | [代码说明](code/chapter10_serving/README.md) | `bash code/chapter10_serving/scripts/run.sh` |

Foundation 的 `solve.sh` 首次生成个人答案；补全 TODO 后，重复同一命令验收，其他题替换题号即可。

## 阅读代码的方法

先从正文理解输入、输出、形状、所有权和状态变化，再按代码说明找到实现与测试。小尺寸用例帮助手工复算，真实模型对照检查权重、分词器和生成结果；框架对照用于理解教学实现与成熟系统的差别。

## 修改运行参数

按代码说明完成构建后，使用可执行程序的参数调整请求、负载或计算实现：

| 参数类型 | 示例 | 改变内容 |
| --- | --- | --- |
| 请求参数 | `--prompt`、`--max-new-tokens` | 单次生成输入与停止条件 |
| 负载参数 | `--batch`、`--iterations` | 性能基准的规模和采样次数 |
| 实现参数 | `--attention-path fused-online` | 选择已编译的注意力实现 |

CMake 选项决定编译哪些后端，运行参数再选择执行路径。完整示例见[引擎代码说明](code/engine/README.md#运行与验证)与[性能实验入口](code/chapter09_performance/README.md#选择实验入口)。

## 可选扩展

| 扩展 | 准备与正文 | 代码与运行 |
| --- | --- | --- |
| CUDA 后端 | [CUDA 环境](source/guides/setup_cuda.md)、[GPU 学习计划](source/guides/gpu_learning_plan.md) | [设备资源与算子](code/cuda/README.md)、[真实生成与服务](code/engine/README.md#运行与验证) |
| 其他真实模型 | [模型能力与支持范围](source/reference/model_support.md) | [引擎集成说明](code/engine/README.md#运行与验证) |
| 多模态 CPU/CUDA | [多模态扩展教程](source/extensions/multimodal/intro.md) | [组件、图文生成与服务](code/multimodal/README.md#运行) |

先查看对应说明中的模型、设备和输入要求，再运行所选阶段的命令。

## 判断验证结果

| 运行内容 | 怎样判断 | 结果范围 |
| --- | --- | --- |
| Foundation 个人答案 | `solve.sh` 的独立用例全部通过 | 当前题目的函数行为 |
| 章节示例与测试 | 示例结果符合代码说明，CTest 全部通过 | 本章默认输入与失败用例 |
| 真实模型或设备对照 | 对应数值、词元和状态检查通过 | 指定模型、设备和输入 |
| 性能对照 | 先通过正确性检查，再比较相同条件下的多轮样本 | 登记负载下的优化效果 |

运行失败时，先查看报错和代码说明中的前置条件；环境和模型问题见 [Chapter00 排错](source/chapter00_quickstart/03_first_inference.md#排查问题)。概念查[术语表](source/reference/glossary.md)，推导查[公式表](source/reference/formulas.md)，实验样本查[资产索引](source/reference/experiment_assets.md)。修改后的全仓与发布检查见[贡献指南](CONTRIBUTING.md#选择验证命令)。
