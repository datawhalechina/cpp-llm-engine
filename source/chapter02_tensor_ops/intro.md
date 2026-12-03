# 02.0 学习张量视图与共享存储

## 本章导读

Chapter 01 已经建立模型形状、数据类型和底层存储概念；本章用独立的 CPU Float32 教学张量实现 1–4 维形状、步长和偏移，并加入 `reshape`、按轴 `slice`、交换轴和 `contiguous()`。二维示例先建立地址直觉，再通过只读输入视图和可写输出视图进入矩阵乘法、解码器与量化线性层。

| 学习线 | 本章怎样学习 | 可验证产物 |
| --- | --- | --- |
| 小尺寸视图练习 | 用二维小数组观察共享存储、变形、切片、转置和显式连续化 | 可直接打印的形状、步长、偏移与共享关系 |
| 高维布局与跨章接口 | 将同一地址公式扩展到 1–4 维，并通过 `TensorViewRef` 交给后续计算后端 | 3D/4D Q/K/V 布局、Chapter03–05 跨章测试 |
| G GPU 扩展坐标 | 保留形状、步长和连续性规则，由 `CudaTensor` 管理设备存储 | CUDA 模块中的上传与设备生命周期测试 |
| M 多模态扩展坐标 | 用相同形状语言描述图像块和嵌入序列 | 多模态对象复用本章的数据布局约定 |

| 实现层次 | 主要对象 | 解决的问题 |
| --- | --- | --- |
| 拥有存储 | `Tensor` 与 `shared_ptr<vector<float>>` | 让共享视图持有同一块主机内存 |
| 布局描述 | `shape`、`strides`、`offset` | 把逻辑索引映射到底层元素位置 |
| 视图变换 | `reshape`、`slice`、`transpose` | 在满足条件时只改变布局，不复制数值 |
| 显式物化 | `contiguous()` | 把非连续逻辑顺序复制为新的连续存储 |
| 跨章引用 | `TensorViewRef`、`MutableTensorViewRef` | 以非拥有方式把地址和布局交给后续算子 |
| 内存复用练习 | FQ23 的持久化 Workspace | 比较分配、打包、传输调用和额外峰值内存 |
| 验证 | 二维与 N 维测试、Chapter03–05 集成测试 | 检查索引、生命周期、失败后原对象和算子输入布局 |

| 本章新术语 | 先这样理解 | 首次解释 |
| --- | --- | --- |
| 形状（`shape`） | 数据按几个维度、每个维度多长来观察 | [`02.2 变形与转置`](./02_reshape.md) |
| 维数（`rank`） | 形状中包含多少个轴 | [`02.1 共享底层存储`](./01_shared_ptr_memory.md) |
| 轴（`axis`） | 形状中某个维度的位置 | [`02.3 切片`](./03_slice.md) |
| 步长（`stride`） | 某一维下标增加 1 时，要跨过多少个元素 | [`02.2 变形与转置`](./02_reshape.md) |
| 偏移（`offset`） | 当前视图从底层存储的第几个元素开始 | [`02.3 切片`](./03_slice.md) |
| 转置（`transpose`） | 交换行列的观察方式，不移动底层数值 | [`02.2 变形与转置`](./02_reshape.md) |
| 视图与底层存储（view / storage） | 多个张量对象可以观察同一份数据 | [`02.1 共享底层存储`](./01_shared_ptr_memory.md) |
| 连续布局（contiguous layout） | 逻辑相邻元素按标准步长连续存放 | [`02.4 执行布局与内存复用`](./04_memory_layout_and_reuse.md) |
| 物化（materialize） | 把逻辑视图复制成拥有独立存储的连续张量 | [`02.4 执行布局与内存复用`](./04_memory_layout_and_reuse.md) |
| 工作区（Workspace） | 跨调用保留并按需增长的临时缓冲区 | [`02.4 执行布局与内存复用`](./04_memory_layout_and_reuse.md) |

![Chapter 02 主图：张量视图与共享存储](../assets/diagrams/chapter02-main.svg)

## 开始学习

阅读时先用二维地址理解共享存储，再把同一套形状、步长和偏移公式推广到更多轴。随后判断执行 View 能否直接进入算子，或是否需要连续化；FQ23 再用独立小程序观察临时内存复用。高维布局与跨章接口仍使用本章的教学张量；3D/4D 测试检查地址与接口协作。真实模型的权重存储与请求上下文在后续模型实现中接入，并借鉴相同的布局规则。

跨章测试分别位于 Chapter03 的矩阵乘、Chapter04 的解码器组件和 Chapter05 的量化线性层，可在学到对应章节时运行。

| 顺序 | 路线 | 页面 | 先看源码 | 读完后应看到什么 |
| --- | --- | --- | --- | --- |
| 1 | 布局与存储 | [`02.1 共享底层存储`](./01_shared_ptr_memory.md) | <a href="https://github.com/datawhalechina/cpp-llm-engine/blob/main/code/chapter02_tensor_ops/include/chapter02_tensor_ops/tensor.h"><code>tensor.h</code></a> | 视图元数据与存储所有权分开 |
| 2 | 视图变换 | [`02.2 变形与转置`](./02_reshape.md)、[`02.3 切片与偏移`](./03_slice.md) | <a href="https://github.com/datawhalechina/cpp-llm-engine/blob/main/code/chapter02_tensor_ops/src/tensor.cpp"><code>tensor.cpp</code></a> | 视图变换只修改布局，元素仍由共享存储持有 |
| 3 | 布局与存储 | [`02.4 执行布局与内存复用`](./04_memory_layout_and_reuse.md) | <a href="https://github.com/datawhalechina/cpp-llm-engine/blob/main/exercises/foundation/problems/fq23_memory_pipeline/README.md"><code>FQ23 Memory Pipeline</code></a> | 区分执行 View、显式物化、持久化 Workspace 与批量复制的成本 |
| 4 | 跨章接口 | [`02.5 张量视图测试`](./05_unit_tests.md) | <a href="https://github.com/datawhalechina/cpp-llm-engine/blob/main/code/chapter02_tensor_ops/tests/chapter02_nd_tensor_test.cpp"><code>chapter02_nd_tensor_test.cpp</code></a> | 1D、3D、4D 索引、公共 View 和失败原子性成立 |
| 5 | 跨章接口 | [`02.6 张量与视图框架对照`](./06_framework_tensor_comparison.md) | [`系统与执行架构`](../reference/architecture.md) | 在 ggml 和 vLLM 中定位视图与执行布局 |

## 验证与下一步

[`Chapter 03`](../chapter03_matmul/intro.md) 接受二维输入，把连续 CPU Float32 视图适配为 `MatmulRequest`。高维输入由调用方先变形，批量矩阵乘法则使用专门的批量接口。

| 验收层级 | 执行入口 | 通过条件 | 本章要求 |
| --- | --- | --- | --- |
| L1 默认 CPU | `bash code/chapter02_tensor_ops/scripts/run.sh` | 示例输出布局与共享关系；两个 CTest 验证 1–4 维索引、变形、转置、切片、`contiguous()` 和失败路径 | 必做 |
| L2 内存练习 | 完成 starter 后运行 `bash scripts/workflows/check_foundation_answer.sh /tmp/fq23-answer/main.cpp` | 输出和传输字节一致；打包路径减少传输调用；较小的第二轮复用 Workspace；同时报告额外峰值内存 | 学完 02.4 后完成 |
| L3 相邻章节 | `bash code/chapter03_matmul/scripts/run.sh`、`bash code/chapter04_attention/scripts/run.sh`、`bash code/chapter05_quantization/scripts/run.sh` | Chapter02 公共视图进入矩阵乘、解码器组件与量化线性层，错误布局在计算前被拒绝 | 学到对应章节后执行 |
| L4 可选 CUDA | `CUDA_HOME=/usr/local/cuda bash code/cuda/scripts/run.sh` | `CudaTensor` 的设备存储、上传与视图输入通过测试 | 学习 GPU 时选做 |
