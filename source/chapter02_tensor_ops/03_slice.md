# 02.3 切片与偏移

`slice` 从已有张量中选择局部窗口。它与 `reshape` 的区别是：变形重新解释整个窗口，切片改变窗口起点和范围。

## 偏移与步长怎样定位窗口

通用 `slice(axis, start, count)` 只改变指定轴。新起点由父视图的偏移、该轴的起始位置和步长决定：

```cpp
new_offset = offset + start * strides[axis];
new_shape[axis] = count;
```

二维四参数 `slice` 是兼容接口，可以同时截取行列窗口。返回的视图更新形状和偏移，并保留父视图的步长，因此可以正确寻址，但不一定连续。

## 实现怎样保护范围和原对象

<a href="https://github.com/datawhalechina/cpp-llm-engine/blob/main/code/chapter02_tensor_ops/src/tensor.cpp"><code>tensor.cpp</code></a> 中的 `try_slice()` 分别检查起点、长度、范围和地址计算溢出，处理顺序为：

```text
父视图 shape/stride/offset
      -> 检查 axis/start/count
      -> 计算子视图 shape/offset
      -> 成功后提交输出
```

输出参数可以指向源对象。实现先在临时对象中完成检查和子视图构造，成功后再替换；轴无效、范围越界或地址溢出时，原视图保持不变。这让调用者可以安全地连续缩小窗口，而不用在每一步复制备份。

## 子视图怎样共享存储

切片结果仍是拥有共享存储句柄的 `Tensor`。父对象销毁后，只要子视图仍然存在，底层元素就继续存活。切片修改共享范围内的元素时，父张量和其他重叠视图可以观察到同一变化。

```text
父张量 [2,3]，stride=[3,1]
  └─ 选择两行中的后两列
     子视图 shape=[2,2]，stride=[3,1]，offset=1
```

跨行切片保留父张量的行步长，因此逻辑元素之间可能夹着未选中的存储位置。下图对照共享窗口和按逻辑顺序复制得到的连续存储。

![张量视图共享存储与显式连续化](../assets/diagrams/chapter02-view-materialization.svg)
