# C++ 语法与工程知识地图

这份地图对应 C++ 写法、背后的原理及其在推理引擎中的源码例子。

![本教程 C++ 语法与工程能力地图](../assets/diagrams/foundation-prerequisite-map.svg)

## 基础表达与类型

| 概念 | 原理 | 源码例子 |
| --- | --- | --- |
| 函数、条件、循环、`struct` | [F00 程序中的概念](./00_cpp_readiness.md#程序中的概念) | [形状与元素数量](https://github.com/datawhalechina/cpp-llm-engine/blob/main/exercises/foundation/solutions/fq02_tensor_shape.cpp) |
| 值、引用、指针、`const`、`auto` | [F01 阅读常见写法](./01_cxx_basics.md#阅读常见写法) | [Chapter02 Tensor](https://github.com/datawhalechina/cpp-llm-engine/blob/main/code/chapter02_tensor_ops/include/chapter02_tensor_ops/tensor.h) |
| `enum class`、`using` 与类型别名 | [F01 阅读常见写法](./01_cxx_basics.md#阅读常见写法) | [请求对象](https://github.com/datawhalechina/cpp-llm-engine/blob/main/code/chapter06_generation/include/chapter06_generation/request.h) |
| `size_t`、类型转换、`sizeof`、字节与位操作 | [F01 数值与字节访问](./01_cxx_basics.md#数值与字节访问) | [Q4_K 解码](https://github.com/datawhalechina/cpp-llm-engine/blob/main/code/chapter05_quantization/src/q4k_dequantize.cpp) |

## 对象、所有权与视图

| 概念 | 原理 | 源码例子 |
| --- | --- | --- |
| 构造、析构、成员初始化、RAII | [F01 所有权](./01_cxx_basics.md#所有权生命周期与容器) | [设备缓冲区](https://github.com/datawhalechina/cpp-llm-engine/blob/main/code/cuda/include/cpp_llm_engine/cuda/device_buffer.h) |
| `=delete`、`=default`、移动与 `noexcept` | [F01 阅读常见写法](./01_cxx_basics.md#阅读常见写法) | [CUDA Tensor](https://github.com/datawhalechina/cpp-llm-engine/blob/main/code/cuda/include/cpp_llm_engine/cuda/cuda_tensor.h) |
| `unique_ptr`、`shared_ptr`、裸指针借用 | [F01 智能指针](./01_cxx_basics.md#智能指针怎样表达所有权) | [Chapter01 Tensor](https://github.com/datawhalechina/cpp-llm-engine/blob/main/code/chapter01_tensor_loader/src/tensor.h) |
| 组合、依赖注入、PImpl | [F05 对象设计](./05_oop_and_design_basics.md#接口语法与内部实现) | [生成组批适配器](https://github.com/datawhalechina/cpp-llm-engine/blob/main/code/engine/include/cpp_llm_engine/cuda_embedding_batch_runner.h) |
| 视图、偏移、步长、别名 | [F08 存储与视图](./08_pytorch_to_cpp_bridge.md#存储视图与模型状态) | [Chapter02 张量与切片](https://github.com/datawhalechina/cpp-llm-engine/blob/main/code/chapter02_tensor_ops/src/tensor.cpp) |

## 泛型与实现选择

| 概念 | 原理 | 源码例子 |
| --- | --- | --- |
| 标准库类模板实例 | [F01 类模板与函数模板](./01_cxx_basics.md#类模板与函数模板) | [Mini Tensor](https://github.com/datawhalechina/cpp-llm-engine/blob/main/exercises/foundation/solutions/fq08_mini_tensor.cpp) |
| 自定义类模板、成员函数模板 | [F01 模板](./01_cxx_basics.md#类模板与函数模板) | [Tensor::from_vector](https://github.com/datawhalechina/cpp-llm-engine/blob/main/code/chapter01_tensor_loader/src/tensor.h) |
| `if constexpr`、类型特征、`static_assert` | [F01 编译期与运行期](./01_cxx_basics.md#编译期检查与运行期选择) | [Tensor 元素类型判断](https://github.com/datawhalechina/cpp-llm-engine/blob/main/code/chapter01_tensor_loader/src/tensor.h) |
| `variant` 与不同类型的元数据 | [F01 编译期与运行期](./01_cxx_basics.md#编译期检查与运行期选择) | [元数据类型](https://github.com/datawhalechina/cpp-llm-engine/blob/main/code/chapter01_tensor_loader/src/model_metadata_adapter.h) |
| 虚函数、虚析构、`override`、`final`、`dynamic_cast` | [F05 接口语法](./05_oop_and_design_basics.md#接口语法与内部实现) | [模型执行器接口](https://github.com/datawhalechina/cpp-llm-engine/blob/main/code/chapter06_generation/include/chapter06_generation/model_executor.h) |
| 格式与分块的非类型模板参数 | [F01 模板](./01_cxx_basics.md#类模板与函数模板) | [量化 GEMV](https://github.com/datawhalechina/cpp-llm-engine/blob/main/code/cuda/src/quantized_gemv_backend.cu) |

## 容器、算法与二进制布局

| 概念 | 原理 | 源码例子 |
| --- | --- | --- |
| `vector`、`array` 与连续缓冲区 | [F06 容器选择](./06_data_structure_algorithm_basics.md#按访问方式选择数据结构) | [Chapter02 Tensor](https://github.com/datawhalechina/cpp-llm-engine/blob/main/code/chapter02_tensor_ops/include/chapter02_tensor_ops/tensor.h) |
| 迭代器、`begin/end`、查找和排序 | [F06 迭代器](./06_data_structure_algorithm_basics.md#迭代器与容器失效) | [MoE 前馈网络](https://github.com/datawhalechina/cpp-llm-engine/blob/main/code/chapter04_attention/src/moe_feed_forward.cpp) |
| `deque`、映射表、前缀树与引用计数 | [F06 数据结构](./06_data_structure_algorithm_basics.md) | [Radix Cache](https://github.com/datawhalechina/cpp-llm-engine/blob/main/code/chapter07_kv_cache/src/radix_prefix_cache.cpp) |
| 溢出检查、量化块布局与对齐 | [F01 字节访问](./01_cxx_basics.md#数值与字节访问) | [量化格式约定](https://github.com/datawhalechina/cpp-llm-engine/blob/main/code/core/include/cpp_llm_engine/core/quantization_contract.h) |

## 文件组织、错误处理与测试

| 概念 | 原理 | 源码例子 |
| --- | --- | --- |
| 头文件、声明/定义、命名空间与链接 | [F02 编译与链接](./02_cmake_build_basics.md#从头文件到可执行程序) | [最小工程实现](https://github.com/datawhalechina/cpp-llm-engine/blob/main/exercises/foundation/solutions/fq17_minimal_project/src/engine.cpp) |
| CMake target、依赖与 CTest | [F02 目标依赖](./02_cmake_build_basics.md#target-与依赖关系) | [最小工程构建](https://github.com/datawhalechina/cpp-llm-engine/blob/main/exercises/foundation/solutions/fq17_minimal_project/CMakeLists.txt) |
| 返回状态、`throw/try/catch`、断言 | [F04 错误传播](./04_debugging_testing_basics.md#状态异常与断言) | [统一状态对象](https://github.com/datawhalechina/cpp-llm-engine/blob/main/code/core/include/cpp_llm_engine/core/status.h) |
| 故障注入、失败回滚与资源检查 | [F04 失败后的状态](./04_debugging_testing_basics.md#验证失败后的状态) | [事务回滚测试](https://github.com/datawhalechina/cpp-llm-engine/blob/main/exercises/foundation/tests/fq19_transaction_rollback_test.cpp) |
| 数值容差与配对性能实验 | [F11 数值验证](./11_numerical_validation.md)、[F13 性能测量](./13_performance_measurement.md) | [配对性能实验](https://github.com/datawhalechina/cpp-llm-engine/blob/main/exercises/foundation/solutions/fq21_paired_benchmark.cpp) |

## 回调、并发与异步生命周期

| 概念 | 原理 | 源码例子 |
| --- | --- | --- |
| Lambda 捕获、`std::function` 与回调 | [F10 回调](./10_concurrency_basics.md#lambda-回调与捕获生命周期) | [生成回调类型](https://github.com/datawhalechina/cpp-llm-engine/blob/main/code/chapter06_generation/include/chapter06_generation/generation_types.h) |
| `thread`、`mutex`、锁的 RAII | [F10 共享状态](./10_concurrency_basics.md#互斥队列与单线程状态机) | [有界工作线程](https://github.com/datawhalechina/cpp-llm-engine/blob/main/exercises/foundation/solutions/fq22_bounded_worker.cpp) |
| 原子变量与任务编号分配 | [F10 原子计数](./10_concurrency_basics.md#原子计数与异步结果) | [请求工作线程](https://github.com/datawhalechina/cpp-llm-engine/blob/main/code/chapter10_serving/src/request_worker.cpp) |
| `promise/future` 的结果交接 | [F10 异步结果](./10_concurrency_basics.md#原子计数与异步结果) | [请求准备收集器](https://github.com/datawhalechina/cpp-llm-engine/blob/main/code/chapter10_serving/src/request_preparer.cpp) |
| 条件变量、谓词等待、停止与 `join` | [F10 Worker 停止](./10_concurrency_basics.md#条件变量与-worker-停止) | [异步服务](https://github.com/datawhalechina/cpp-llm-engine/blob/main/code/chapter10_serving/src/async_service.cpp) |
| 状态机、预留/提交/回滚、取消与超时 | [F04 失败后的状态](./04_debugging_testing_basics.md#验证失败后的状态) | [分页缓存事务](https://github.com/datawhalechina/cpp-llm-engine/blob/main/code/chapter07_kv_cache/src/paged_kv_cache.cpp) |
| 设备指针、异步复制、流、事件 | [F12 设备资源](./12_cuda_resource_lifecycle.md) | [CUDA 执行上下文](https://github.com/datawhalechina/cpp-llm-engine/blob/main/code/cuda/include/cpp_llm_engine/cuda/cuda_execution_context.h) |
