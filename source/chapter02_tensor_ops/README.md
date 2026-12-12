# 02.0 学习张量视图与共享存储

同一块数据可以被不同形状、步长和偏移解释。本章用 CPU Float32 张量学习共享存储、变形、切片与转置，并区分只改变观察方式的视图和真正复制数据的连续化操作。

![Chapter 02 主图：张量视图与共享存储](../assets/diagrams/chapter02-main.svg)

这些布局规则从二维推广到 1–4 维，后续算子通过只读输入视图和可写输出视图访问数据。GPU 张量和图像张量也需要明确布局与存储生命周期。

## 正文目录

| 页面 | 核心问题 |
| --- | --- |
| [02.1 共享底层存储](./01_shared_ptr_memory.md) | 多个张量怎样共享数据并保持存储有效 |
| [02.2 变形与转置](./02_reshape.md) | 形状与步长怎样改变索引含义 |
| [02.3 切片与偏移](./03_slice.md) | 子视图怎样定位原存储中的元素 |
| [02.4 执行布局与内存复用](./04_memory_layout_and_reuse.md) | 何时直接使用视图，何时复制，以及怎样复用临时内存 |
| [02.5 张量视图测试](./05_unit_tests.md) | 怎样检查索引、共享关系、越界与失败后的状态 |
| [02.6 张量与视图框架对照](./06_framework_tensor_comparison.md) | 不同框架怎样表达视图和执行布局 |

代码结构、源码索引与运行入口见[本章代码说明](https://github.com/datawhalechina/cpp-llm-engine/blob/main/code/chapter02_tensor_ops/README.md)。
