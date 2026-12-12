# 多模态六任务学习计划

这条路线用 SmolVLM 500M Instruct 学习图文推理：图片经过预处理、视觉编码和投影，与文本向量组成统一嵌入序列，再交给语言模型生成回答。

先按 [CPU 学习计划](./cpu_learning_plan.md)理解模型加载、张量、算子和解码器；进入图文生成与服务阶段时，再学习 Chapter06–10 的请求状态、缓存、调度、性能测量与服务。首轮可在 CPU 上逐阶段完成，CUDA 作为可选进阶。

![多模态六任务学习路线](../assets/diagrams/multimodal-six-task-learning-route.svg)

## 六个阶段

| 阶段 | 阅读入口 | 重点理解与检查 |
| --- | --- | --- |
| 1. 固定模型与图片基线 | [扩展导读](../extensions/multimodal/intro.md) | 语言模型、视觉权重文件（mmproj）、图片和问题怎样配合；用外部实现获得对照输出 |
| 2. 完成图片预处理 | [图片预算与动态切图](../extensions/multimodal/01_image_preprocessing.md) | 缩放、补边、切图与图像块（Patch）提取；核对形状和空间顺序 |
| 3. 读取视觉模型 | [mmproj 与视觉编码器](../extensions/multimodal/02_vision_encoder.md) | 配置、张量布局和量化格式怎样确定权重的读取方式 |
| 4. 执行视觉编码器 | [mmproj 与视觉编码器](../extensions/multimodal/02_vision_encoder.md) | SigLIP 的双向注意力怎样融合图片信息；逐层对照 12 层编码器的数值结果 |
| 5. 拼接统一嵌入 | [投影层与运行时交接](../extensions/multimodal/03_runtime_handoff.md) | 投影层匹配语言模型宽度，视觉与文本向量按提示词顺序拼接；复用已有生成循环和 K/V |
| 6. 测量并提供服务 | [运行时交接](../extensions/multimodal/03_runtime_handoff.md)、[Chapter09](../chapter09_performance/README.md)、[Chapter10](../chapter10_serving/README.md) | 同步与流式响应各自对应正确的图片和问题；请求结束后释放资源，分阶段测量预处理、视觉编码、语言预填充和解码耗时 |

模型准备、组件测试和逐项真实验证命令见[多模态代码说明](https://github.com/datawhalechina/cpp-llm-engine/blob/main/code/multimodal/README.md)。先对照外部基线，再逐阶段检查教程实现的数值与生成结果。

## 按需补充与进阶

学习 CUDA 前，按 [GPU 学习计划](./gpu_learning_plan.md)准备环境并理解设备资源。多模态 CUDA 路径仍在 CPU 上完成图片解码与预处理，将视觉编码、投影和语言解码放到 GPU；生成、缓存、调度和服务继续复用语言模型主线的接口。

多请求服务从同图不同问题、同问题不同图片的响应归属开始，再检查不同停止长度、短请求释放及新请求补位。已有 CUDA 对照使用进程内 HTTP 适配器；真实网络并发与长期压力需要另设负载。具体场景、数值对照和性能结果见[多模态实验资产](../reference/experiment_assets.md#多模态cuda-与正确性资产)，模型运行范围见[模型支持说明](../reference/model_support.md)。
