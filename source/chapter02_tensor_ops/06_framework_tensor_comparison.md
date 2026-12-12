# 02.6 张量与视图框架对照：数据不动，观察方式改变

本章的 1–4 维 `reshape`、按轴 `slice` 和 `transpose` 共享一份 CPU 存储。对照生产实现时，先检查维数、形状、步长、偏移和底层存储，再判断操作是否真的零拷贝。

## 对象映射

下面按对象职责对照。教程的 `reshape` 只接受连续视图；PyTorch 的 [`view`](https://docs.pytorch.org/docs/stable/generated/torch.Tensor.view.html) 接受形状与步长兼容的布局，[`reshape`](https://docs.pytorch.org/docs/stable/generated/torch.reshape.html) 还可以通过复制完成变形。

| 教程对象 | Python（PyTorch） | ggml / `llama.cpp` | vLLM 运行时 |
| --- | --- | --- | --- |
| 共享存储（`storage_`） | Storage 与 Tensor 视图 | 张量数据缓冲区 / 后端缓冲区 | 缓存张量和执行缓冲区 |
| `shape`、`stride`、`offset` | size、stride、storage offset | `ggml_tensor` 元数据 | 块表、槽位映射、张量视图 |
| `reshape` | `view`（共享）/ `reshape`（可能复制） | 变形/视图图算子 | 模型执行器中的形状变换 |
| `slice` | 基本切片与 `narrow` 视图 | 视图/偏移操作 | K/V 块或词元窗口寻址 |
| `transpose` | `transpose` / `permute` | 置换/转置图算子 | Q/K/V 轴变换 |
| `contiguous()` | `contiguous()` | 连续化/复制图算子 | 模型执行器中的布局整理 |
| `TensorContract` | 算子输入检查 | 后端的形状/类型检查 | 工作进程/后端输入约束 |
| FQ23 的可复用工作区 | 算子临时张量与缓存分配 | 后端执行缓冲区 | 模型执行器的中间缓冲区 |

## 教学实现与生产实现

本章使用连续 CPU Float32 存储；视图可以通过步长表达非连续布局，算子入口再决定是否要求连续。

| 本章与配套练习 | 生产系统常见能力 |
| --- | --- |
| 1–4 维变形、按轴切片和按轴转置 | 广播、任意维数和内存格式 |
| 形状、步长、偏移检查与显式连续化 | 更多内存格式和异步复制 |
| FQ23 的持久化 CPU 工作区 | 内存池、分配器和设备工作区 |
| CPU 生命周期与越界检查 | GPU 分配器、CUDA 流和异步释放 |
| 线性窗口切片 | 分页 K/V、前缀共享和写时复制 |

## 继续阅读源码

1. 一个视图销毁后，底层存储为什么仍可能有效？
2. 变形在什么条件下可以只改元数据，什么时候必须复制？
3. Workspace 减少分配次数时，为什么还要记录常驻容量？
4. 分页 KV Cache 的块表与本章的偏移/步长有什么共同点？

| 项目卡 | 在本章中的用途 |
| --- | --- |
| [llama.cpp](../reference/ecosystem/local_and_delivery.md#llama-cpp) | ggml 张量、视图与后端缓冲区 |
| [vLLM](../reference/ecosystem/production_frameworks.md#vllm) | 张量布局在分页 K/V Cache 中的应用 |
