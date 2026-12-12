# 05.3 接收已解析的量化权重

Chapter01 读取 GGUF 目录、模型元数据和张量载荷。Chapter05 接收解析后的名称、形状、GGML 类型和字节范围，把它们交给对应的量化解码与线性层路径。

## 从 GGUF 目录到计算视图

文件加载和量化计算之间需要保留四类信息：

| 信息 | 由谁提供 | Chapter05 怎样使用 |
| --- | --- | --- |
| 张量名称 | Chapter01 GGUF 目录 | 映射到注意力、FFN 或 LM Head 权重 |
| 逻辑形状 | GGUF 张量元数据 | 检查线性层输入输出维度 |
| 量化类型 | GGUF 中的 GGML 类型编号 | 选择 Q2_K、Q3_K、Q4_K、Q5_0、Q5_1、Q5_K、Q6_K、Q8_0 或 IQ4_NL 解码规则 |
| 权重地址与字节数 | Chapter01 `Tensor` 持有的字节存储 | 构造只读 `QuantizedMatrixView` 并检查分块数量 |

真实 GGUF 格式把 scale、minimum 和 quant bits 放在各自 block 内，不使用教学 INT8 Tensor 的单个 `scale` 字段。执行代码必须根据量化类型计算预期字节数，拒绝 shape 与 payload 不匹配的输入。

## 所有权与执行接口

Chapter01 把文件中的权重字节读入 `Tensor` 的共享存储，上层模型持有这些权重对象。`QuantizedMatrixView` 借用这份内存，使用期间须有权重持有者存活；文件读取完成后，文件句柄可以关闭。激活通过 Chapter02 的连续 Float32 视图传入。

数据交接顺序是：

```text
GGUF 目录与 payload
    -> 名称 / shape / GGML type / 字节范围
    -> QuantizedMatrixView
    -> CPU: 独立参考 / QuantizedLinearPolicy -> 标量或 AVX2
    -> CUDA: 上传设备权重 -> CudaExecutionContext -> 设备计算核
```

这条链路复用打包权重，量化计算后端直接接收解析结果。文件格式错误在 Chapter01 报告，分块长度或线性层形状错误在 Chapter05 报告。
