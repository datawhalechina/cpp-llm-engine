# 01.6 模型加载器框架对照

Chapter01 把外部模型文件转换为内部配置、分词器、张量映射和模型布局。生产框架支持更多格式、设备和并行加载策略，但仍要完成相同的数据转换。

## 对象映射

Python 侧以 [Transformers](https://huggingface.co/docs/transformers/model_doc/auto)（PyTorch 后端）提供配置、模型和分词器入口，以 [PyTorch 的参数加载接口](https://docs.pytorch.org/docs/stable/generated/torch.nn.Module.html#torch.nn.Module.load_state_dict)装配按名称组织的权重。下表按加载职责与教程、llama.cpp 和 vLLM 对照，具体文件格式和对象结构可以不同。

| 教程对象 | Python（Transformers / PyTorch） | `llama.cpp` | vLLM |
| --- | --- | --- | --- |
| `GgufReader`、`GgufTensorLoader`：读取权重 | Transformers：`AutoModel.from_pretrained()` 中的检查点读取 | GGUF 读取器、模型加载器 | 检查点加载器 |
| `ModelMetadataAdapter`、`ModelConfig`：转换配置 | Transformers：`AutoConfig.from_pretrained()` 及返回的配置对象 | 架构元数据、模型参数 | 模型配置、加载配置 |
| `ModelBuilder`、分层权重加载器：装配模型 | PyTorch：`load_state_dict()` 按名称载入参数与持久缓冲区 | 模型张量创建与加载 | 参数名映射和权重加载 |
| `TokenizerMetadataAdapter`、`RealTokenizer`：准备分词器 | Transformers：`AutoTokenizer.from_pretrained()` | GGUF 分词器元数据与分词接口 | 分词器配置与实例 |

## 教学实现与生产实现

| Chapter01 可验证对象 | 生产系统常见能力 |
| --- | --- |
| TinyLlama、Qwen3、Qwen1.5-MoE 和 DeepSeek-V2-Lite GGUF | SafeTensors、分片检查点、远程模型仓库 |
| CPU 张量映射和显式权重数据 | mmap、异步读取、设备放置和权重缓存 |
| 稠密、MoE 与 MLA 结构检查及名称映射 | 更多模型架构注册、张量并行切分 |
| 元数据、形状、数据类型的明确错误 | 延迟加载、分布式加载和恢复策略 |

模型家族变化首先出现在加载器：架构标识、元数据键、张量名称、词表和量化类型都可能不同。GGUF 是共同的文件容器，各模型仍需要自己的配置转换和结构检查。接入状态见[模型支持表](../reference/model_support.md)。

## 继续阅读源码

阅读生产项目时，可以沿以下问题定位代码：

1. 张量名称在什么时候从文件结构转换为模型参数？
2. 配置、权重索引和权重数据分别在哪一步校验？
3. 增加一种检查点格式时，哪些内部对象保持不变？

| 项目卡 | 阅读方向 |
| --- | --- |
| [llama.cpp](../reference/ecosystem/local_and_delivery.md#llama-cpp) | GGUF 读取器、模型参数和 mmap 加载 |
| [vLLM](../reference/ecosystem/production_frameworks.md#vllm) | 多格式检查点加载器、设备放置和并行权重映射 |
