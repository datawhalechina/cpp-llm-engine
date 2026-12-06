# 05.7 量化实现与框架对照

本章把量化拆成格式解析、分块解码、线性层执行、计算后端策略和数值对照。生产框架还要根据设备能力、模型层和吞吐目标选择量化路径。

## 对象映射

| 教程对象 | 生产框架中的对应物 | 阅读重点 |
| --- | --- | --- |
| 九种 GGUF block reader | ggml quantized type/format | scale、min、quant bits 与非线性码表怎样布局 |
| reference dequantize | reference quant kernels | fused 实现用什么结果校验 |
| scalar/AVX2 fused Linear | CPU quantized GEMV/GEMM | 是否避免完整反量化中间量 |
| `QuantizedLinearPolicy` | quantization method/backend dispatch | dtype、硬件和 shape 怎样选择实现 |
| Decoder/ServiceCore 正确性与性能对照 | engine accuracy/performance regression | 优化是否同时守住输出与性能 |

## 四个框架怎样选择量化执行

下表按 2026-12-05 的官方文档与公开源码核对，比较格式与执行路径的连接方式。运行时支持取决于模型、设备和框架版本；这里不作跨框架速度排名。

| 框架与来源 | 怎样实现 | 对应本章的学习问题 |
| --- | --- | --- |
| [vLLM 量化设计](https://docs.vllm.ai/en/latest/features/quantization/) | 量化配置为 Linear/MoE 选择量化方法，再按格式与硬件选择计算后端 | GGUF 格式解码、`QuantizedLinearPolicy` 与计算核选择为什么要分开 |
| [SGLang 量化配置](https://docs.sglang.io/docs/advanced_features/quantization) | 区分量化方法、FP8/FP4 GEMM 后端和 MoE 后端；部分组合提供自动选择与显式覆盖 | 同一种低精度格式为什么仍有多种计算路径，选项如何进入实验记录 |
| [TensorRT-LLM 量化](https://nvidia.github.io/TensorRT-LLM/features/quantization.html) | 可用 ModelOpt 离线量化生成模型资产，再由设备运行时执行；权重/激活精度与 K/V 精度分别配置 | 校准、资产格式和运行时计算核分别属于哪一层 |
| [DeepInfer 配置检查](https://github.com/deepseek-ai/DeepInfer/blob/main/deepinfer/hugging_face/config.py) | 当前 HF 接入检查 FP8 量化方法、FP4 专家、动态激活与块缩放配置，绑定受支持的模型布局 | 模型资产和硬件计算核强耦合时，为什么应在加载时拒绝不匹配配置 |

教程的 GGUF Q4_K/Q5_K 等块格式与 FP8/FP4 是不同表示，不能只凭位宽互换。权重量化与激活量化在本章讨论，动态历史状态的量化继续看 [Chapter07 的 K/V 量化](../chapter07_kv_cache/next/06_production_extensions.md#kv-cache-量化改变什么)。

## 教学实现与生产实现

| 本章可验证对象 | 生产系统常见能力 | 增加它解决什么问题 |
| --- | --- | --- |
| INT8 教学格式、九种 GGUF 格式与模型内混合量化 | AWQ、GPTQ、FP8 等多格式 | 适配不同模型资产和硬件能力 |
| block reference 与 fused CPU Linear | GPU quantized GEMM | 降低设备端带宽和计算成本 |
| Float32 激活输入 | SmoothQuant、W8A8、FP8 activation | 让低精度表示继续进入矩阵计算 |
| scalar/AVX2 显式策略 | 自动硬件调优和 tactic selection | 为不同 shape 选择稳定高效实现 |
| Tensor、Decoder、服务级回归 | 校准和训练后量化工具链 | 在部署前控制精度损失 |

## 继续阅读源码

1. 量化格式的 block layout 在 loader、Tensor 和 kernel 之间怎样保持一致？
2. fused Linear 省掉了哪个中间量，误差基线来自哪里？
3. backend policy 的选择依据是硬件能力、shape、格式，还是三者共同决定？

| 项目卡 | 在本章中的用途 |
| --- | --- |
| [llama.cpp](../reference/ecosystem/local_and_delivery.md#llama-cpp) | GGUF block、非线性码表与 CPU 量化 kernel |
| [vLLM](../reference/ecosystem/production_frameworks.md#vllm) | quant method 与模型 Linear 的绑定 |
| [TensorRT-LLM](../reference/ecosystem/production_frameworks.md#tensorrt-llm) | GPU 量化 kernel、workspace 和执行策略 |

## 验证与衔接

```bash
bash code/chapter05_quantization/scripts/run.sh
```

先用组件测试确认九种量化格式共享线性层接口，再用集成测试核对 Q4_K/Q6_K/Q8_0 如何接收 Chapter02 激活视图。前者覆盖格式实现，后者检查公共激活接口；[`05.8 量化在生成运行时中的位置`](./08_quantization_in_serving_runtime.md) 将继续追踪解码器和生成运行时怎样调用该接口。
