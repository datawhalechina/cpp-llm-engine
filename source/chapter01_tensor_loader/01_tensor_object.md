# 01.1 张量对象（`Tensor`）

模型文件中的每个权重都需要名称、形状、数据类型和底层存储。本章的 `Tensor` 保存这些信息，让加载器能按名称查找权重，并检查数据是否完整。

## Tensor 保存哪些信息

`Tensor` 保存以下字段：

| 信息 | 当前实现 | 后续用途 |
| --- | --- | --- |
| 名称 | `name_` | 按模型结构约束定位权重 |
| 逻辑布局 | `shape_`、`dtype_` | 校验元素数量和算子输入 |
| 存储位置 | `device_`，当前为 CPU | 标明加载后的权重位于主机内存 |
| 物理数据 | `shared_ptr<vector<byte>>` | 共享底层存储并管理生命周期 |
| 视图起点 | `offset_bytes_` | 定位当前权重数据的起始字节 |
| 权重字节数 | `payload_bytes_` | 记录量化权重的实际存储大小 |

形状（shape）描述各维长度，数据类型决定元素怎样编码。例如，形状为 `[2, 3]` 的 Float32 权重有 `2 × 3 = 6` 个元素，需要 `6 × 4 = 24` 字节。`numel()` 返回元素数量，`bytes()` 返回权重所需字节数；量化权重按块编码，字节数由原始数据记录。

存储大小与权重大小可以不同。若这 24 字节从距存储起点 16 字节处开始，`offset_bytes()` 为 `16`，存储至少需要 40 字节。`raw_data()` 返回已经加上偏移的地址，读取时只访问属于当前权重的范围。

![形状为 2×3 的 Float32 权重在字节存储中的偏移与有效范围](../assets/diagrams/chapter01-tensor-byte-storage.svg)

## 从输入数据构造 Tensor

普通数值与文件原始字节使用不同的构造方式：

| 接口 | 数据处理 |
| --- | --- |
| `from_vector<T>()` | 核对形状与元素数量，将数值复制到字节存储 |
| `to_vector<T>()` | 核对数据类型和剩余存储长度，再还原数值 |
| `from_raw_bytes()` | 保留文件中的原始字节；具体格式由加载器校验 |

复制 `Tensor` 时，两份对象共享底层存储；移动时转移对象状态。最后一个持有者释放后，存储随之释放。对应接口和实现见 <a href="https://github.com/datawhalechina/cpp-llm-engine/blob/main/code/chapter01_tensor_loader/src/tensor.h"><code>tensor.h</code></a> 与 <a href="https://github.com/datawhalechina/cpp-llm-engine/blob/main/code/chapter01_tensor_loader/src/tensor.cpp"><code>tensor.cpp</code></a>。

本章对象用于保存模型权重；Chapter02 使用独立的 Float32 教学张量学习形状变换与视图。
