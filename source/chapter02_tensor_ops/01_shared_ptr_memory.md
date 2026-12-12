# 02.1 共享底层存储

Chapter01 的权重张量已经区分逻辑形状和物理字节。Chapter02 使用独立的 Float32 教学张量，把这个概念扩展成可操作的视图：多个视图共享同一份底层存储，形状或窗口变化不必复制数据。

## 底层存储与视图怎样分开

底层存储（storage）保存元素，视图（view）保存观察方式：

| 视图字段 | 回答的问题 |
| --- | --- |
| `shape` | 每个维度有多长 |
| `stride` | 下标增加 1 时跨过多少个元素 |
| `offset` | 当前视图从底层存储的哪个元素开始 |
| 存储句柄 | 哪个对象保证底层数据仍然存活 |

维数（`rank`）是形状中轴的数量。教程实现接受 1–4 维，连续布局的步长从最后一维向前计算。元素数量与连续步长的定义见 [`F-TENSOR-01`](../reference/formulas.md#f-tensor-01) 和 [`F-TENSOR-02`](../reference/formulas.md#f-tensor-02)。

| 维数 | 示例形状 | 连续步长 | 推理对象 |
| --- | --- | --- | --- |
| 1 | `[hidden]` | `[1]` | 归一化权重、单个向量 |
| 2 | `[tokens, hidden]` | `[hidden, 1]` | 隐藏状态、权重矩阵 |
| 3 | `[tokens, heads, head_dim]` | `[heads×head_dim, head_dim, 1]` | Q/K/V |
| 4 | `[batch, tokens, heads, head_dim]` | `[tokens×heads×head_dim, heads×head_dim, head_dim, 1]` | 注意力、KV Cache 执行输入 |

<a href="https://github.com/datawhalechina/cpp-llm-engine/blob/main/code/chapter02_tensor_ops/include/chapter02_tensor_ops/tensor.h"><code>tensor.h</code></a> 使用 `shared_ptr<vector<float>>` 保存共享所有权。复制张量只复制视图描述和存储句柄，不复制元素：

```cpp
Tensor original(2, 2, 1.0f);
Tensor view = original;
```

复制视图会增加共享存储的引用计数，最后一个持有者销毁后才释放元素。因此，父张量销毁后，仍持有存储句柄的子视图可以继续使用。`shares_storage_with()` 检查是否共享，`storage_use_count()` 观察持有者数量。

## 共享存储怎样支持后续操作

`reshape` 复用整个观察窗口，只改变形状和连续步长；`slice` 复用某个轴的局部窗口；`transpose` 交换两个轴的形状和步长。三种操作都建立在同一个共享存储上。
