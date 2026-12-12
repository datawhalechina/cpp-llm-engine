# 01.0 加载模型权重并建立张量对象

本章把模型文件转换为配置和权重张量，把用户文本转换为词元编号。先用小文件看清读取与检查过程，再进入真实 GGUF：元数据描述模型结构，张量目录定位权重，结构约束检查名称与形状是否匹配。

![Chapter 01 主图：模型文件和文本输入转换为内部对象](../assets/diagrams/chapter01-main.svg)

模型架构变化会增加字段和权重布局；GPU 上传接在主机解析之后，多模态也可复用文件读取器。

## 正文目录

| 页面 | 核心问题 |
| --- | --- |
| [01.1 张量对象](./01_tensor_object.md) | 名称、形状、类型与底层字节怎样组成张量 |
| [01.2 教学权重格式](./02_teaching_weight_format.md) | 一个小文件怎样保存可检查的权重 |
| [01.3 教学文件的加载与校验](./03_model_loader_validation.md) | 怎样恢复张量，以及读取中途失败时怎样处理结果 |
| [01.4 输入要求与分词器](./04_input_contract_and_tokenizer.md) | 文本怎样转换为模型使用的词元编号 |
| [01.5 模型元数据与 GGUF](./05_model_metadata_and_gguf.md) | 真实文件怎样提供配置、权重与不同模型的结构约束 |
| [01.6 加载器框架对照](./06_framework_loader_comparison.md) | 成熟框架怎样分开格式解析、权重加载与模型装配 |

代码结构、源码索引与运行入口见[本章代码说明](https://github.com/datawhalechina/cpp-llm-engine/blob/main/code/chapter01_tensor_loader/README.md)。
