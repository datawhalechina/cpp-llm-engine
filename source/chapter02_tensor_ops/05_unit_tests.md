# 02.5 张量视图测试

张量操作除了数值正确，还要保持预期的共享关系，并在非法输入时返回明确错误。本节用固定小张量检查这些行为。

## 测试哪些视图行为

测试分成五类：

| 类型 | 主要断言 |
| --- | --- |
| 地址与数值 | 变形、切片与转置按形状、步长和偏移读取预期元素 |
| 共享与生命周期 | 父张量与视图共享存储，任一拥有对象存活时元素仍有效 |
| 执行引用 | 只读与可写 `TensorViewRef` 保留基址和布局，存储由 `Tensor` 持有 |
| 连续化 | 非连续视图物化为标准布局，连续视图复用原存储 |
| 失败处理 | 越界、溢出或布局错误返回 `Status`，原地变换失败时保留原视图 |

<a href="https://github.com/datawhalechina/cpp-llm-engine/blob/main/code/chapter02_tensor_ops/tests/chapter02_nd_tensor_test.cpp"><code>chapter02_nd_tensor_test.cpp</code></a> 使用固定 1D、3D、4D 形状。例如，`[2,3,4]` 的连续步长为 `[12,4,1]`；调用 `transpose(0,2)` 交换第 0、2 轴后，形状为 `[4,3,2]`，步长为 `[1,4,12]`。测试还核对连续化前后的逻辑值一致。二维测试继续保证 Chapter03 使用的 `rows / cols / at(row,col)` 接口兼容。

公共接口测试还会调用 `TensorContract::validate_element_view()`，检查视图的最大可达元素没有超过存储字节范围。二维测试通过切片的可写引用修改底层元素，再从父张量读取同一位置，证明写入遵循偏移且没有发生复制。

## 运行测试

```bash
bash code/chapter02_tensor_ops/scripts/run.sh
```

脚本先运行布局示例，再执行二维测试 `chapter02_tensor_ops_test` 和 N 维测试 `chapter02_nd_tensor_test`。源码索引与构建配置见[代码说明](https://github.com/datawhalechina/cpp-llm-engine/blob/main/code/chapter02_tensor_ops/README.md#运行与验证)。
