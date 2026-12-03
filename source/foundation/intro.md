# Foundation 基础准备

Foundation 帮助你补齐阅读推理引擎代码所需的基础：C++ 对象与所有权、构建测试、数据布局、并发，以及数值和性能验证。按当前章节选择需要的内容，学习 GPU 时再加入 CUDA 环境与设备资源。

![Foundation 能力位置与学习路线](../assets/diagrams/foundation-overview.svg)

## 从哪里开始

| 当前基础 | 建议入口 | 先做什么 |
| --- | --- | --- |
| C++ 基础较弱 | [F00 就绪自测](./00_cpp_readiness.md) | 从 `FQ02 → FQ05 → FQ07` 起步，先练数据、边界和队列 |
| 已能编译和运行 C++ 程序 | [知识地图与源码索引](./knowledge_map.md) | 按所读章节查缺补漏，例如所有权、模板或并发 |
| 准备学习 CUDA 路线 | [F03 CUDA 环境](./03_cuda_environment_basics.md)、[F12 设备资源](./12_cuda_resource_lifecycle.md) | 检查工具链，再学习设备内存、stream 与完成事件 |

查概念、语法和源码用[知识地图](./knowledge_map.md)，找配套题目用[正文与练习映射](./exercise_map.md)。完整题序与各阶段目标见[题库学习路线](https://github.com/datawhalechina/cpp-llm-engine/blob/main/exercises/foundation/README.md#推荐题库顺序)。

## 怎样练习

1. 阅读对应原理和题目说明，确认输入、输出与完成标准。
2. 复制并完成 starter，用单题 README 中的命令编译、运行自己的答案。
3. 对照完成标准检查结果和错误路径；需要时查阅参考实现，并运行题库参考回归作辅助检查。

starter、参考实现和验证命令的具体用法见[题库说明](https://github.com/datawhalechina/cpp-llm-engine/blob/main/exercises/foundation/README.md#如何完成一道题)。CUDA 专项验证按 F03、F12 的步骤进行。

## 何时进入主线

能独立编译和运行小程序后，就可以进入 [Chapter00](../chapter00_quickstart/intro.md)，建立真实模型运行印象。基础较弱时，先用上面的三道起步题达到这个状态；所有权、模板、缓存、并发和性能测量随所读章节继续学习。
