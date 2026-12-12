# 05.2 用 Tensor 表达教学量化数据

量化公式要进入代码，首先需要保存整数数据、形状和缩放因子。本节使用 Chapter05 的最小二维 `Tensor` 对照 Float32 与 INT8 表示；Chapter02 的通用 N 维张量继续负责跨章激活视图。

## 数据类型与存储

<a href="https://github.com/datawhalechina/cpp-llm-engine/blob/main/code/chapter05_quantization/include/chapter05_quantization/tensor.h"><code>tensor.h</code></a> 当前只声明两种数据类型：

```cpp
enum class DType {
    Float32,
    Int8,
};
```

Float32 和 INT8 分别保存在类型明确的共享数组中，`dtype` 决定哪个数组有效。INT8 Tensor 还保存一个标量 `scale`，`at()` 使用 `q * scale` 返回浮点观察值，`at_int8()` 则读取原始整数。

| 对象 | 保存内容 | 允许的观察 |
| --- | --- | --- |
| Float32 Tensor | 行列、`vector<float>` | `at(row, col)` |
| INT8 Tensor | 行列、`vector<int8_t>`、scale | `at_int8()`、`at()`、`dequantize()` |
| Chapter02 Tensor | N 维 shape、stride、offset、共享 storage | reshape、slice、连续化和公共 View |

Chapter05 的教学对象保存数据类型与反量化参数；跨章执行则由公共只读/可写视图把 Chapter02 激活交给量化线性层。

## 构造、读取与失败条件

`Tensor::from_float()` 和 `Tensor::from_int8()` 先检查行列非零、元素数无溢出且与输入长度一致；INT8 还要求缩放因子是有限正数。构造失败返回 `ready()==false` 的对象。读取时，越界索引或对 Float32 调用 `at_int8()` 会抛出 `std::out_of_range`；INT8 的 `at()` 则按缩放因子返回浮点值。

数据类型描述元素怎样存储，量化格式还要描述一组元素怎样共享缩放参数。Q4_K/Q6_K 的打包载荷具有独立分块布局，由 `QuantizedMatrixView` 和对应解码器表达。
