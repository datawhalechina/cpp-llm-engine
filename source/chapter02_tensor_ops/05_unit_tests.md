# 02.5 张量视图测试

本节验证 `code/chapter02_tensor_ops` 中的 Tensor、View 和连续化行为。FQ23 的 Workspace 与传输指标由练习自己的参考实现验证，不属于这两个 Chapter02 CTest。

## 测试哪些视图行为

二维兼容测试和 N 维测试共同覆盖以下证据：

| 类型 | 主要断言 |
| --- | --- |
| 地址与数值 | 变形、切片与转置按形状、步长和偏移读取预期元素 |
| 共享与生命周期 | 父张量与视图共享存储，任一拥有对象存活时元素仍有效 |
| 执行 View | 只读与可写 `TensorViewRef` 保留基址和契约，但不拥有存储 |
| 连续化 | 非连续视图物化为标准布局，连续视图复用原存储 |
| 失败原子性 | 越界、溢出或布局错误返回 `Status`，原对象和输出保持不变 |

<a href="https://github.com/datawhalechina/cpp-llm-engine/blob/main/code/chapter02_tensor_ops/tests/chapter02_nd_tensor_test.cpp"><code>chapter02_nd_tensor_test.cpp</code></a> 使用固定 1D、3D、4D 形状，验证 `[2,3,4]` 的连续步长为 `[12,4,1]`，交换轴后为 `[1,4,12]`，并检查物化前后的逻辑值一致。二维测试继续保证 Chapter03 使用的 `rows / cols / at(row,col)` 接口兼容。

公共接口测试还会调用 `TensorContract::validate_element_view()`，检查视图的最大可达元素没有超过存储字节范围。二维测试通过切片的可写引用修改底层元素，再从父张量读取同一位置，证明写入遵循偏移且没有发生复制。

## 正常路径与失败路径

小尺寸固定输入能直接暴露地址错误。正常用例检查合法视图的数值和布局，错误用例检查非连续变形、越界切片和溢出会在进入后续算子前返回明确状态。

## 验证与衔接

```bash
bash code/chapter02_tensor_ops/scripts/run.sh
```

脚本构建并运行二维/三维示例，随后执行 `chapter02_tensor_ops_test` 和 `chapter02_nd_tensor_test` 两个 CTest。通过条件包括 1–4 维索引、共享关系、连续化、地址范围、生命周期以及只读和可写视图引用全部符合预期。Chapter03–05 的集成测试继续验证公共视图进入矩阵乘、解码器组件和量化线性层后的布局检查与失败行为。
