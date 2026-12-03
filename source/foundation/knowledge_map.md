# C++ 语法与工程知识地图

这份地图用于读懂本教程的 C++17 代码：先找到不熟悉的写法，再进入原理、练习和真实源码。范围包括 CPU 主线使用的语法、对象设计、构建测试与并发方法，以及 CUDA 扩展需要的编译时参数和资源操作。

## 怎样使用

| 分级 | 什么时候读 | 学到什么程度 |
| --- | --- | --- |
| 必学 | 开始阅读相关主线代码前 | 能解释写法、对象生命周期和输入输出 |
| 按需 | 第一次遇到对应接口或工程问题时 | 能找到调用者、所有者和验证入口 |
| CUDA 选读 | 开始 GPU 路线时 | 能区分主机与设备操作及完成时刻 |

先用 [F00](./00_cpp_readiness.md)选择起点。准备运行 Chapter00 时只需基础语法与构建能力，其他主题按章节补充。图中实线箭头旁的文字说明关系；各行是用途映射，不表示必须从第一行顺序学到最后一行。

![本教程 C++ 语法与工程能力地图](../assets/diagrams/foundation-prerequisite-map.svg)

## 基础表达与类型

| 分级 | 写法或概念 | 原理入口 | 练习或验证 | 源码落点 |
| --- | --- | --- | --- | --- |
| 必学 | 函数、条件、循环、`struct` | [F00 自测](./00_cpp_readiness.md) | 改写自测程序；FQ02/FQ07 | [形状与存储](https://github.com/datawhalechina/cpp-llm-engine/blob/main/exercises/foundation/fq02_tensor_shape.cpp) |
| 必学 | 值、引用、指针、`const`、`auto` | [F01 阅读常见写法](./01_cxx_basics.md#阅读常见写法) | FQ01/FQ08，解释复制和借用 | [Chapter02 Tensor](https://github.com/datawhalechina/cpp-llm-engine/blob/main/code/chapter02_tensor_ops/include/chapter02_tensor_ops/tensor.h) |
| 必学 | `enum class`、`using` 与类型别名 | [F01 阅读常见写法](./01_cxx_basics.md#阅读常见写法) | FQ09 状态迁移 | [请求对象](https://github.com/datawhalechina/cpp-llm-engine/blob/main/code/chapter06_generation/include/chapter06_generation/request.h) |
| 按需 | `size_t`、类型转换、`sizeof`、字节与位操作 | [F01 数值与字节访问](./01_cxx_basics.md#数值与字节访问) | FQ05 范围检查；Chapter05 格式对照 | [Q4_K 解码](https://github.com/datawhalechina/cpp-llm-engine/blob/main/code/chapter05_quantization/src/q4k_dequantize.cpp) |

## 对象、所有权与视图

| 分级 | 写法或概念 | 原理入口 | 练习或验证 | 源码落点 |
| --- | --- | --- | --- | --- |
| 必学 | 构造、析构、成员初始化、RAII | [F01 所有权](./01_cxx_basics.md#核心语义) | FQ01/FQ12 | [设备缓冲区](https://github.com/datawhalechina/cpp-llm-engine/blob/main/code/cuda/include/cpp_llm_engine/cuda/device_buffer.h)；资源思想也适用于 CPU |
| 必学 | `=delete`、`=default`、移动与 `noexcept` | [F01 阅读常见写法](./01_cxx_basics.md#阅读常见写法) | FQ01 转移所有权，FQ12 禁止复制 | [CUDA Tensor](https://github.com/datawhalechina/cpp-llm-engine/blob/main/code/cuda/include/cpp_llm_engine/cuda/cuda_tensor.h) |
| 必学 | `unique_ptr`、`shared_ptr`、裸指针借用 | [F01 智能指针](./01_cxx_basics.md#智能指针怎样表达所有权) | FQ01/FQ08，根对象销毁后的视图 | [Chapter01 Tensor](https://github.com/datawhalechina/cpp-llm-engine/blob/main/code/chapter01_tensor_loader/src/tensor.h) |
| 按需 | 组合、依赖注入、PImpl | [F05 对象设计](./05_oop_and_design_basics.md#接口语法与内部实现) | FQ17 选做；阅读对象构造与析构位置 | [生成组批适配器](https://github.com/datawhalechina/cpp-llm-engine/blob/main/code/engine/include/cpp_llm_engine/cuda_embedding_batch_runner.h) |
| 按需 | 视图、偏移、步长、别名 | [F06 布局](./06_data_structure_algorithm_basics.md#布局与复杂度) | FQ03/FQ08/FQ13 | [Chapter02 切片](../chapter02_tensor_ops/03_slice.md) |

## 泛型与实现选择

| 分级 | 写法或概念 | 原理入口 | 练习或验证 | 源码落点 |
| --- | --- | --- | --- | --- |
| 必学 | 读取标准库类模板实例 | [F01 类模板与函数模板](./01_cxx_basics.md#类模板与函数模板) | 在 FQ08 中辨认 `shared_ptr<T[]>` | [Mini Tensor](https://github.com/datawhalechina/cpp-llm-engine/blob/main/exercises/foundation/fq08_mini_tensor.cpp) |
| 按需 | 自定义类模板、成员函数模板 | [F01 模板](./01_cxx_basics.md#类模板与函数模板) | FQ08 类模板选做；Float32 基线保留 | [Tensor::from_vector](https://github.com/datawhalechina/cpp-llm-engine/blob/main/code/chapter01_tensor_loader/src/tensor.h)；Tensor 本身是普通类 |
| 按需 | `if constexpr`、类型特征、`static_assert` | [F01 编译期与运行期](./01_cxx_basics.md#编译期检查与运行期选择) | Chapter01 类型读写和 Chapter05 量化布局测试 | [Tensor 元素类型判断](https://github.com/datawhalechina/cpp-llm-engine/blob/main/code/chapter01_tensor_loader/src/tensor.h) |
| 按需 | `variant` 与不同类型的元数据 | [F01 编译期与运行期](./01_cxx_basics.md#编译期检查与运行期选择) | Chapter01 metadata/schema 测试 | [元数据类型](https://github.com/datawhalechina/cpp-llm-engine/blob/main/code/chapter01_tensor_loader/src/model_metadata_adapter.h) |
| 按需 | 虚函数、虚析构、`override`、`final`、`dynamic_cast` | [F05 接口语法](./05_oop_and_design_basics.md#接口语法与内部实现) | FQ17 后端与测试替身选做；执行器类型检查 | [模型执行器接口](https://github.com/datawhalechina/cpp-llm-engine/blob/main/code/chapter06_generation/include/chapter06_generation/model_executor.h) |
| CUDA 选读 | 格式与分块的非类型模板参数 | [F01 模板](./01_cxx_basics.md#类模板与函数模板)、[F07](./07_cuda_common_libraries.md) | CUDA 量化计算核与 CPU 对照 | [量化 GEMV](https://github.com/datawhalechina/cpp-llm-engine/blob/main/code/cuda/src/quantized_gemv_backend.cu) |

## 容器、算法与二进制布局

| 分级 | 写法或概念 | 原理入口 | 练习或验证 | 源码落点 |
| --- | --- | --- | --- | --- |
| 必学 | `vector`、`array` 与连续缓冲区 | [F06 容器选择](./06_data_structure_algorithm_basics.md#按访问方式选择数据结构) | FQ02/FQ03/FQ08 | Chapter01–02 Tensor |
| 按需 | 迭代器、`begin/end`、查找和排序 | [F06 迭代器](./06_data_structure_algorithm_basics.md#迭代器与容器失效) | FQ07 队列操作；Chapter04 稳定 Top-K | [MoE 前馈网络](https://github.com/datawhalechina/cpp-llm-engine/blob/main/code/chapter04_attention/src/moe_feed_forward.cpp) |
| 按需 | `deque`、映射表、前缀树与引用计数 | [F06 数据结构](./06_data_structure_algorithm_basics.md) | FQ07/FQ11/FQ15；Chapter07 前缀缓存测试 | [Radix Cache](https://github.com/datawhalechina/cpp-llm-engine/blob/main/code/chapter07_kv_cache/src/radix_prefix_cache.cpp) |
| 按需 | 溢出检查、量化块布局与对齐 | [F01 字节访问](./01_cxx_basics.md#数值与字节访问)、[F06](./06_data_structure_algorithm_basics.md) | FQ05；Chapter05 解码与误差测试 | [量化格式约定](https://github.com/datawhalechina/cpp-llm-engine/blob/main/code/core/include/cpp_llm_engine/core/quantization_contract.h) |

## 文件组织、错误处理与测试

| 分级 | 写法或概念 | 原理入口 | 练习或验证 | 源码落点 |
| --- | --- | --- | --- | --- |
| 必学 | 头文件、声明/定义、命名空间与链接 | [F02 编译与链接](./02_cmake_build_basics.md#从头文件到可执行程序) | FQ04/FQ17，多文件工程 | [Foundation 最小工程](https://github.com/datawhalechina/cpp-llm-engine/blob/main/exercises/foundation/problems/fq17_minimal_project/README.md) |
| 必学 | CMake target、依赖、Debug/Release、CTest | [F02](./02_cmake_build_basics.md) | FQ04/FQ17 | 各章 CMakeLists 与测试入口 |
| 必学 | 返回状态、`throw/try/catch`、断言 | [F04 错误传播](./04_debugging_testing_basics.md#状态异常与断言) | FQ05/FQ19；失败后的状态与资源检查 | [统一状态对象](https://github.com/datawhalechina/cpp-llm-engine/blob/main/code/core/include/cpp_llm_engine/core/status.h) |
| 按需 | 故障注入、数值容差与配对性能实验 | [F04](./04_debugging_testing_basics.md)、[F11](./11_numerical_validation.md)、[F13](./13_performance_measurement.md) | FQ18/FQ19/FQ21/FQ23 | Chapter03–05、07–10 的验证入口 |

## 回调、并发与异步生命周期

| 分级 | 写法或概念 | 原理入口 | 练习或验证 | 源码落点 |
| --- | --- | --- | --- | --- |
| 按需 | Lambda 捕获、`std::function` 与回调 | [F10 回调](./10_concurrency_basics.md#lambda-回调与捕获生命周期) | FQ22 中辨认谓词；Chapter06/10 回调测试 | [生成回调类型](https://github.com/datawhalechina/cpp-llm-engine/blob/main/code/chapter06_generation/include/chapter06_generation/generation_types.h) |
| 按需 | `thread`、`mutex`、锁的 RAII | [F10 共享状态](./10_concurrency_basics.md#互斥队列与单线程状态机) | FQ22 有界 Worker | [Worker 练习](https://github.com/datawhalechina/cpp-llm-engine/blob/main/exercises/foundation/fq22_bounded_worker.cpp) |
| 按需 | 原子变量与任务编号分配 | [F10 原子计数](./10_concurrency_basics.md#原子计数与异步结果) | Chapter10 Worker 测试 | [任务 Worker](https://github.com/datawhalechina/cpp-llm-engine/blob/main/code/chapter10_serving/src/request_worker.cpp) |
| 按需 | `promise/future` 的结果交接 | [F10 异步结果](./10_concurrency_basics.md#原子计数与异步结果) | Chapter10 请求准备器测试 | [请求准备收集器](https://github.com/datawhalechina/cpp-llm-engine/blob/main/code/chapter10_serving/src/request_preparer.cpp) |
| 按需 | 条件变量、谓词等待、停止与 `join` | [F10 Worker 停止](./10_concurrency_basics.md#条件变量与-worker-停止) | FQ22，重复停止与任务终态 | [异步服务](https://github.com/datawhalechina/cpp-llm-engine/blob/main/code/chapter10_serving/src/async_service.cpp) |
| 按需 | 状态机、预留/提交/回滚、取消与超时 | [F04](./04_debugging_testing_basics.md#验证失败后的状态)、[F10](./10_concurrency_basics.md) | FQ09/FQ16/FQ19/FQ22 | Chapter06–08、10 |
| CUDA 选读 | 设备指针、异步复制、stream、event | [F12](./12_cuda_resource_lifecycle.md) | FQ20/FQ23 语义练习及 CUDA 选做 | [CUDA Context](https://github.com/datawhalechina/cpp-llm-engine/blob/main/code/cuda/include/cpp_llm_engine/cuda/cuda_execution_context.h) |

## 从哪里继续

需要看对象关系时，回到 [F01 所有权与模板图](./01_cxx_basics.md)、[F05 接口与工厂图](./05_oop_and_design_basics.md)或 [F10 并发完成图](./10_concurrency_basics.md)。需要动手时，打开[正文与练习映射](./exercise_map.md)。表中“选做”和“主线验证”分别标出学习者扩展与已有验证入口，不等同于新增默认题目。
