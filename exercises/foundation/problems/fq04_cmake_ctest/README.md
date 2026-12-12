# FQ04：构建与测试注册

C++ 接口和实现已提供，只补 `CMakeLists.txt` 中的 TODO，将源码组织成三个目标：

| 目标 | 类型 | 源码 |
| --- | --- | --- |
| `fq04_arithmetic` | 静态或共享库 | `src/arithmetic.cpp` |
| `fq04_demo` | 可执行程序 | `app/main.cpp` |
| `fq04_test` | 测试程序 | `tests/arithmetic_test.cpp` |

两个程序都直接链接该库，通过库获得公开头文件路径和 C++17 要求。启用 CTest 并注册 `fq04_test`；需要编译选项时使用 `target_compile_options`。

在仓库根目录运行同一命令准备、检查答案：

```bash
bash exercises/foundation/solve.sh fq04
```

按输出路径打开答案工程，补全 `CMakeLists.txt` 后重复同一命令。独立测试会链接你构建的库并调用其中的接口。

对应 [F02 构建基础](/foundation/02_cmake_build_basics)。
