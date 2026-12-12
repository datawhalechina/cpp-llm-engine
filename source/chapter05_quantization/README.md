# 05.0 用仅权重量化减少权重存储并建立计算路径

量化用较少位数保存近似数值。本章聚焦仅权重量化：权重以低比特格式存储，计算时恢复近似值，输入激活与输出保持浮点。学习重点是存储怎样变化、误差从哪里产生，以及怎样把量化权重接入线性层。

![Chapter 05 主图：浮点与量化 Linear 路径对照](../assets/diagrams/chapter05-main.svg)

从教学 INT8 到真实 GGUF 分块格式，再到 CPU、SIMD 和 CUDA 执行，格式解析与计算后端分别处理字节解释和乘加。激活量化与 K/V 量化用于对照不同量化对象。

## 正文目录

| 页面 | 核心问题 |
| --- | --- |
| [05.1 量化基础](./01_quantization_basics.md) | 缩放、舍入与分块怎样引入误差，不同量化对象有什么区别 |
| [05.2 表达量化数据](./02_extend_tensor.md) | 类型、载荷与缩放参数怎样进入张量对象 |
| [05.3 接收量化权重](./03_load_quantized_weights.md) | 怎样按 GGUF 类型与形状检查权重字节 |
| [05.4 反量化算子](./04_dequantize_op.md) | 打包位、缩放参数与码表怎样还原近似数值 |
| [05.5 量化线性层](./05_linear_with_quant.md) | 怎样融合解码与点积，并选择不同执行实现 |
| [05.6 精度验证](./06_accuracy_validation.md) | 怎样比较元素误差、候选分数与生成决策 |
| [05.7 量化框架对照](./07_tensorrt_gemma_vllm_comparison.md) | 成熟框架怎样选择量化对象与计算路径 |
| [05.8 量化在生成运行时中的位置](./08_quantization_in_serving_runtime.md) | 量化后端怎样连接模型执行与服务 |

代码结构、源码索引与运行入口见[本章代码说明](https://github.com/datawhalechina/cpp-llm-engine/blob/main/code/chapter05_quantization/README.md)。
