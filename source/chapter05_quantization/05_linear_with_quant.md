# 05.5 在量化权重上执行线性计算

线性层接收激活、打包权重和输出空间，按量化格式与执行策略选择实现。参考与融合路径使用相同权重，输入输出形状保持一致。

## 从参考路径到融合线性层

本节沿用模型权重布局 `W[N,K]`：单词元计算 `y = W x`，多行激活计算 `Y = X W^T`。Chapter03 的右操作数 `rhs[K,N]` 对应这里的 `W^T`。

参考路径先还原完整浮点权重，再执行点积；融合路径读取一个量化分块后立即累加，省去完整权重数组。下面是算法镜像，`decode_block()` 返回块内位置与还原值：

```python
def linear_reference(packed_weight, input_vector):
    float_weight = dequantize_all_blocks(packed_weight)
    return matrix_vector_product(float_weight, input_vector)


def linear_fused(packed_weight, input_vector):
    output = zeros(packed_weight.output_rows)
    for output_row in range(packed_weight.output_rows):
        for block_id, block in enumerate(packed_weight.row_blocks(output_row)):
            column_base = block_id * packed_weight.block_elements
            for local_column, weight in decode_block(block):
                column = column_base + local_column
                output[output_row] += weight * input_vector[column]
    return output
```

| 算法动作 | C++ 对象或源码 | 验证重点 |
| --- | --- | --- |
| 建立浮点基线 | `Q4KLinearReference`、`Q6KLinearReference` | 先解码同一份权重，再计算固定输出 |
| block 内直接乘加 | `q4k_kernel.cpp`、`q6k_kernel.cpp` | 块内位置加块起始列，省去完整浮点权重数组 |
| 选择 CPU 实现 | `QuantizedLinearPolicy` | 格式、策略与已注册的硬件能力匹配 |
| 单行与批量执行 | `compute_quantized_linear()`、`compute_quantized_linear_batch()` | 与独立参考比较形状和数值 |

## 计算后端策略与统一接口

CPU 默认使用可移植标量融合实现；Q4_K 和 Q6_K 还提供 AVX2/FMA 向量乘加。真实解码器分别保存注意力、FFN 和 LM Head 的策略，在同一线性接口内选择计算实现。

下面显式指定 Q4_K 使用 AVX2。调用方须向 `registry` 登记已构建且运行机器支持的实现；缺少对应后端时返回错误：

```cpp
chapter05_quantization::QuantizedLinearPolicy policy;
policy.q4k = chapter05_quantization::QuantizedLinearBackendKind::Avx2Fused;
auto status = chapter05_quantization::compute_quantized_linear(
    request, policy, registry);
```

CUDA 使用独立的 `CudaExecutionContext`、设备权重和工作区。下表区分完整反量化与融合计算，参考结果均来自同一份打包权重：

| 路径 | 中间权重存储 | 计算方式 |
| --- | --- | --- |
| 独立参考 | 完整 Float32 数组 | 先反量化，再标量点积 |
| CPU 标量融合 | 无完整浮点权重副本；部分格式使用块临时值 | 按块解码并累加 |
| CPU AVX2/FMA 融合 | 无完整浮点权重副本 | 分组解码与向量乘加 |
| CUDA 基线 | Float32 工作区 | 设备反量化后调用 cuBLAS SGEMM |
| CUDA 融合 GEMV | 无完整浮点权重副本 | 解码、点积与行归约在同一计算核内完成 |

下图中 CPU 独立参考由测试单独调用，`QuantizedLinearPolicy` 选择标量或 AVX2；CUDA 走设备执行上下文。每次计算选择一条执行路径：

![单行与批量量化线性层的参考、CPU 策略及 CUDA 执行接口](../assets/diagrams/chapter05-q4k-backend.svg)

## Packed 权重与激活视图

`QuantizedMatrixView` 借用打包载荷，保存字节数、权重行列和量化格式。`compute_quantized_linear_views()` 接收 Chapter02 的连续 Float32 激活：一维表示单词元，二维表示多行，输出分别为 `[N]` 和 `[B,N]`。

二维输入转换为 `LinearBatchRequest`。Q3_K、Q4_K、Q5_K、Q6_K 和 Q8_0 的 CPU 标量批量实现让一个解码值参与多行累加，其他格式通过公共逐行接口执行。Q5_K 使用块临时值；AVX2 批量入口则逐行调用单行 SIMD 实现。

Qwen1.5-MoE 先按专家收集词元，再把同一专家接收的多行输入交给此接口。逐词元和按专家分组两种方法的差别在于权重读取与解码次数，数值比较使用相同路由和权重，见[专家分组实验](../reference/experiment_assets.md#exp-cpu-13)。

适配器先计算整批临时结果，成功后再写入输出视图。非连续激活由调用方先执行 `contiguous()`，打包权重的字节数须与格式及形状匹配。

## CUDA 融合 GEMV 怎样访问内存和归约

逐词元解码的输入为 `x[K]`。GEMV 即通用矩阵向量乘法，第 `r` 个输出沿权重行累加：

```text
y[r] = sum(W[r,k] * x[k]), k = 0 ... K-1
```

完整反量化基线先把权重写成 Float32 工作区，再由 cuBLAS 读取。融合路径让一个线程块处理一条输出行，在线程寄存器中解码、乘加和归约，只把最终结果写回显存。线程索引与尾部边界见 [F-CUDA-01](../reference/formulas.md#f-cuda-01)。

批量输入 `[B,K]` 在数学上属于矩阵乘法。这里称批量 GEMV，是因为少量激活行沿用单向量计算核的组织方式，共用一条权重行的读取和解码。图中 Q4_K/Q6_K 的固定四行实现让每个线程持有四个累加器，再对四行分别归约：

![Q4_K/Q6_K 固定四行融合 GEMV 的权重复用与归约示例](../assets/diagrams/chapter05-cuda-fused-gemv.svg)

小批量不足四行时，固定实现仍保留相应累加器和归约空间。自适应路径在提交前按批量大小选择已编译的分块版本；线程数、解码方式和最大分块还取决于格式。下面区分通用基线与格式专用路径：

| 执行路径 | 每线程块的线程数 | 一组输入行的大小 | 权重访问与归约 |
| --- | ---: | --- | --- |
| 通用固定四行基线 | 256 | 固定 4 行 | 各线程解码局部列，8 个线程束的部分和写入共享内存，再由首个线程束合并 |
| Q4_K/Q6_K 自适应 | 256 | 1、2 或 4 行 | 每线程对应超级块内一个列位置，同一解码值参与多行乘加 |
| IQ4_NL 单线程束 | 32 | 1、2 或 4 行 | 每通道对应 32 元素块中的一个值，束内洗牌归约 |
| Q2_K/Q3_K 单线程束 | 32 | 1、2 或 4 行 | 每通道读取打包字节，顺序提取多个值；分组参数经洗牌广播 |
| Q8_0 单线程束 | 32 | 1、2、4 或 8 行 | 每通道解码一个值，多行共享解码，束内归约 |

线程束（Warp）包含 32 个线程，通道（lane）是束内线程编号。洗牌（shuffle）让线程交换寄存器值；归约把局部乘加结果汇成一个输出。256 线程实现使用 8 个共享部分和，单线程束实现直接完成归约。

IQ4_NL 每块只有 32 个权重，单线程束可以省去其余线程束的空工作与同步。Q2_K/Q3_K 虽然每超级块有 256 个权重，单线程束仍可通过顺序解包覆盖全部元素：Q2_K 从同一字节提取多个 2-bit 值，Q3_K 组合低两位、高位掩码和六位分组缩放参数，再广播给其他通道。Q8_0 的字节解码更直接，可以尝试让更多输入行复用一次读取。

这些路径以寄存器数量、共享内存、指令和同步成本换取权重复用。扩大分块会增加每线程累加器；减少线程数也会减少并行度。需要分别测量，不能由块内权重数直接决定线程数。对应证据包括[自适应分块](../reference/experiment_assets.md#exp-gpu-14)、[真实 TinyLlama 批量解码](../reference/experiment_assets.md#exp-gpu-15)、[IQ4_NL](../reference/experiment_assets.md#exp-gpu-24)、[Q2_K](../reference/experiment_assets.md#exp-gpu-26)、[Q3_K](../reference/experiment_assets.md#exp-gpu-29)和[SmolVLM Q8_0](../reference/experiment_assets.md#exp-mm-cuda-03)。

参考、标量融合、SIMD 与激活视图的检查方式统一见 [05.6 精度验证](./06_accuracy_validation.md#运行验证)。性能采样与瓶颈分析按 Chapter09 的方法进行。
