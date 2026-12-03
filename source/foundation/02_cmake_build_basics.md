# F02 CMake 与构建基础

CMake 在本教程中把源码、库、应用和测试组织成可重复构建的目标（target）。先掌握目标依赖，再进入 Chapter 00 和后续章节。

## 从头文件到可执行程序

头文件声明类型和可调用接口，`.cpp` 定义具体函数。`#include` 在预处理时引入声明，每个源文件分别编译为目标文件，链接器再把调用连接到相应定义。能找到头文件而没有链接实现库时，仍会出现未定义符号。

`#pragma once` 或 include guard 防止同一翻译单元重复展开头文件；普通非内联函数的实现通常放在一个 `.cpp` 中。模板定义通常需要在实例化处可见，因此常与声明一起放在头文件；显式实例化属于按需深入主题。

`namespace cpp_llm_engine::cuda` 把名称组织在命名空间中，减少不同模块的同名冲突；命名空间不创建线程、设备或动态库。`using` 可以为类型起别名，也可以在局部引入名称，读代码时仍要找到名称原本的定义。

构建时，`target_include_directories` 表达头文件搜索位置，`target_link_libraries` 表达链接依赖，编译特性和宏定义选择对应代码路径。CMake 的 target 与 C++ 命名空间是两种不同的组织方式。

## Target 与依赖关系

| 需要掌握 | 直接用途 |
| --- | --- |
| `add_library`、`add_executable` | 拆分 engine、demo 和测试 |
| `target_link_libraries` | 表达依赖方向 |
| `target_include_directories` | 暴露最小接口 |
| out-of-source build | 隔离源码和产物 |
| Debug / Release | 分开做正确性和性能验证 |

## 最小构建图

```text
core library
   ├──> app
   └──> test
```

| target | 输入 | 输出 | 责任 |
| --- | --- | --- | --- |
| `core` | `src/core.cpp`、公开头文件 | library | 可复用逻辑 |
| `app` | `main.cpp` + `core` | executable | 展示运行结果 |
| `test` | 测试代码 + `core` | executable / CTest | 固定行为 |

## 最小示例

```cmake
cmake_minimum_required(VERSION 3.20)
project(mini_engine LANGUAGES CXX)

add_library(core src/core.cpp)
target_compile_features(core PUBLIC cxx_std_17)
target_include_directories(core PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)

add_executable(app app/main.cpp)
target_link_libraries(app PRIVATE core)

add_executable(core_test tests/core_test.cpp)
target_link_libraries(core_test PRIVATE core)
enable_testing()
add_test(NAME core_test COMMAND core_test)
```

把编译选项挂在对应目标上，可以避免全局选项影响其他模块。

## 验证与练习

```bash
cmake -S . -B build
cmake --build build
ctest --test-dir build --output-on-failure
```

对应练习见 [Foundation 正文与练习映射](./exercise_map.md)，直接完成 `FQ04`；把 library、app、test 和 workspace 组合起来时完成 `FQ17`。
