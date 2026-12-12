# F02 CMake 与构建基础

CMake 把源码、库、应用和测试组织成构建目标（target），记录它们的编译要求与依赖关系。

## 编译器、语言标准与构建工具

编译器把源码转换为目标机器可以执行的代码。Linux 常见 GCC 的 `g++` 与 Clang 的 `clang++`，Windows 原生环境常见 MSVC 的 `cl.exe`；本教程的 Bash 命令使用 Linux/WSL2 环境。C++17 表示源码采用的语言标准，同一个编译器通常可以选择多个标准版本。

| 工具 | 负责什么 | 调用方式 |
| --- | --- | --- |
| C++ 编译器 | 检查语法、类型并生成代码 | 编译 `.cpp`，例如 `g++ -std=c++17` |
| 链接器 | 合并目标文件与库，解析函数和变量的定义 | 通常由 `g++`、`clang++` 等编译驱动程序调用 |
| CMake | 查找工具、组织目标和依赖，生成构建规则 | `cmake -S ... -B ...` |
| Make / Ninja | 按规则决定哪些文件需要重新编译并调用工具 | `cmake --build ...` 使用所选生成器执行构建 |
| CTest | 运行已构建的测试并汇总结果 | `ctest --test-dir ...` |

```text
源码 → 预处理 → 编译 → 汇编 → 目标文件 → 链接 → 可执行程序
                          ↑                  ↑
                    编译器工具链           其他目标文件与库
```

预处理展开 `#include` 和宏；编译检查 C++ 并生成汇编；汇编生成目标文件；链接连接各个定义。日常一次编译命令通常会自动完成其中多个步骤。

以 `build_probe.cpp` 为例：

```cpp
#include <iostream>

int main() {
    constexpr int answer = 6 * 7;
    std::cout << answer << '\n';
}
```

下面的命令分别生成预处理文本、汇编、目标文件和可执行文件：

```bash
g++ -std=c++17 -E build_probe.cpp -o build_probe.ii
g++ -std=c++17 -S build_probe.cpp -o build_probe.s
g++ -std=c++17 -c build_probe.cpp -o build_probe.o
g++ build_probe.o -o build_probe
./build_probe
```

最后输出 `42`。目标文件暂时保留尚待链接的引用；C++ 链接通常使用 `g++` 而非直接调用 `ld`，由驱动程序带上标准库和启动文件。

## 从头文件到可执行程序

头文件声明类型和可调用接口，`.cpp` 定义具体函数。`#include` 在预处理时引入声明，每个源文件分别编译为目标文件，链接器再把调用连接到相应定义。能找到头文件而没有链接实现库时，仍会出现未定义符号。

`#pragma once` 或头文件保护宏（include guard）防止同一翻译单元重复展开头文件；普通非内联函数的实现通常放在一个 `.cpp` 中。模板定义通常需要在实例化处可见，因此常与声明一起放在头文件。

`namespace cpp_llm_engine::cuda` 把名称组织在命名空间中，减少不同模块的同名冲突；命名空间不创建线程、设备或动态库。`using` 可以为类型起别名，也可以在局部引入名称，读代码时仍要找到名称原本的定义。

构建时，`target_include_directories` 表达头文件搜索位置，`target_link_libraries` 表达链接依赖，编译特性和宏定义选择对应代码路径。CMake 的 target 与 C++ 命名空间是两种不同的组织方式。

## Target 与依赖关系

每个目标记录自己的源码、公开接口和依赖。`PRIVATE` 属性只用于当前目标；`PUBLIC` 属性还会传递给依赖它的目标。例如库公开头文件路径后，应用与测试只需链接该库即可找到接口。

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

首次配置时可用 `-DCMAKE_CXX_COMPILER=clang++` 选择编译器。切换工具链时使用新的构建目录，避免继续使用旧的 CMake 缓存；`cmake --build build --verbose` 可查看实际编译和链接命令。Linux 上的静态库常为 `.a`，链接时取出需要的目标代码；动态库常为 `.so`，程序运行时还需要加载相应库文件。

| 现象 | 所在阶段 | 先检查 |
| --- | --- | --- |
| 找不到头文件 | 预处理 | 安装位置与头文件搜索路径 |
| 语法或类型错误 | 编译 | 报错行、编译器版本与 C++ 标准 |
| `undefined reference` | 链接 | 定义是否编译、目标是否链接对应库 |
| 无法加载共享库 | 程序启动 | 动态库是否存在，运行时搜索路径是否正确 |
| 程序启动后结果错误 | 执行 | 输入、算法与状态测试 |

`add_executable` 构建测试程序，`add_test` 才把它注册给 CTest。测试程序需要调用被测库并检查结果；仅有目标或仅能编译，都不能说明测试覆盖了实现。
