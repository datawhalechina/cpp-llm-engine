# 02.4 执行布局与内存复用

前三节建立了拥有共享存储的 `Tensor`。算子入口还需要一个更小的非拥有对象描述地址和布局，并在布局不满足要求时显式物化。本节连接张量视图与执行边界，再用独立练习观察临时缓冲区复用的成本。

## 从拥有对象导出执行 View

`TensorContract` 保存形状、步长、存储偏移、存储字节数、数据类型和设备。`view_ref()` 把契约与只读存储地址组合成 `TensorViewRef`；`mutable_view_ref()` 为调用方已经准备好的输出存储提供可写引用：

```text
拥有对象 Tensor
  ├─ view_ref()         -> const 地址 + TensorContract
  └─ mutable_view_ref() ->       地址 + TensorContract
```

两种引用都不增加共享引用计数。调用方必须让对应 `Tensor` 或其他共享视图覆盖整个算子调用周期。可写引用可以转换为只读引用，反向转换则不允许。Chapter03–05 使用同一公共 View 检查地址范围、CPU Float32 类型和连续行优先布局。

## 连续化把布局转换成本显式化

跨行切片和转置通常产生非连续视图。只接受连续布局的算子不会静默复制；调用者先执行 `contiguous()`，让复制位置和成本保持可见：

```text
连续输入     -> contiguous() -> 共享原存储和偏移
非连续输入   -> contiguous() -> 按逻辑顺序复制到新存储
```

新存储使用 `offset=0` 和标准连续步长。`data()` 只为状态正常且连续的视图返回当前首元素地址，非连续视图返回空指针。零拷贝 View 减少复制，但访问顺序仍会影响缓存局部性；是否物化要结合下游算子的布局能力判断。

## 临时缓冲区与持久化 Workspace

逐次调用都创建临时 `vector`，会重复执行容量增长、分配和释放。Workspace 把临时存储提升为执行对象的一部分，只在容量不足时增长：

```text
required <= capacity : 复用已有存储
required >  capacity : 扩容后执行，并记录一次增长
```

Workspace 适合生命周期清楚、同一时刻只由一个任务使用的中间结果。并发和异步执行还要保护复用时机，相关资源规则留到 Foundation CUDA 资源与 Chapter09 展开。

持久化缓冲区也有成本。按最大负载保留容量会降低分配次数，却可能提高常驻内存。实现应记录容量和增长次数，而不是只观察运行时间。

## 用原因指标比较内存路径

FQ23 使用一个独立 CPU 小程序比较两条路径：逐行创建临时缓冲并传输，或者先写入持久化 Workspace 再执行一次传输。

```text
逐行路径：row0 copy -> row1 copy -> row2 copy
打包路径：rows -> contiguous workspace -> one copy
```

打包路径减少传输调用，却增加一次 Workspace 写入，并可能保留更大的临时内存。因此至少同时记录：

| 指标 | 回答的问题 |
| --- | --- |
| 逻辑分配或扩容次数 | 是否仍在每轮重复申请临时存储 |
| 打包字节数 | 为合并传输新增了多少内存写入 |
| 传输调用次数 | 固定调用开销是否减少 |
| 传输字节数 | 两条路径是否处理了相同数据量 |
| 额外峰值存活字节 | Workspace 为复用保留了多少内存 |

这些原因指标解释路径差异，但不直接代表运行时间。两条路径先检查输出和传输字节一致，再按 Chapter09 的配对实验比较端到端时间。

## 在后续章节继续展开

| 内存问题 | 后续位置 |
| --- | --- |
| 量化权重减少模型体积和带宽 | [Chapter05 量化](../chapter05_quantization/intro.md) |
| K/V 按块分配、引用与回收 | [Chapter07 K/V Cache](../chapter07_kv_cache/next/intro.md) |
| Pinned Memory、Stream、Event 和异步复用 | [Foundation CUDA 资源](../foundation/12_cuda_resource_lifecycle.md) |
| 分配、复制、峰值内存和流水线 A/B | [Chapter09 流水线优化](../chapter09_performance/next/06_pipeline_optimization.md) |

## 验证与练习

先运行 `bash code/chapter02_tensor_ops/scripts/run.sh`，观察 View 与 `contiguous()` 的共享和复制边界。随后完成 <a href="https://github.com/datawhalechina/cpp-llm-engine/blob/main/exercises/foundation/problems/fq23_memory_pipeline/README.md"><code>FQ23 Memory Pipeline</code></a>：CPU 必做部分比较逐行临时缓冲与持久化打包 Workspace；CUDA 选做部分在 Foundation 资源规则上继续练习 Pinned Memory、异步 H2D 和槽位复用。
