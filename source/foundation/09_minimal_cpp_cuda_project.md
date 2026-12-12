# F09 组织最小 C++/CUDA 工程

把前面的所有权、构建与测试组合成一个工程：实现库提供接口，应用调用接口，测试检查实际实现。CMake 写法见 [F02](./02_cmake_build_basics.md)。

## 文件与对象

| 位置 | 作用 |
| --- | --- |
| `include/engine.h` | 声明 `Workspace` 和 `EngineStep` |
| `src/engine.cpp` | 定义资源管理与计算行为 |
| `app/main.cpp` | 创建引擎并运行示例 |
| `tests/engine_test.cpp` | 用固定输入验证结果和状态 |

`EngineStep` 的成员 `Workspace` 持有临时数组。引擎对象销毁时，成员自动释放数组；库是这些类型的代码实现集合，运行时资源由具体对象持有。

## 目标依赖

```text
foundation_engine
       ├──> engine_demo
       └──> engine_test
```

应用与测试链接同一个库，公开头文件路径和语言要求由库传递。这样测试调用的是应用实际使用的实现，而不是另写一份计算逻辑。

增加 CUDA 时，在相同接口后接设备实现；设备内存、流和事件的生命周期见 [F12](./12_cuda_resource_lifecycle.md)。
