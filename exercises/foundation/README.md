# Foundation 基础练习

23 道 C++17 练习，均可在 CPU 上完成，支持 Linux/WSL2。

## 如何完成一道题

在仓库根目录运行：

```bash
bash exercises/foundation/solve.sh fq06
```

按输出路径打开答案，补全 TODO 后，再运行同一命令检查。其他题替换题号即可。

## 题目索引

基础较弱时，可从 FQ02 → FQ05 → FQ07 起步。

| 题目 | 练习内容 | 先读 |
| --- | --- | --- |
| [`FQ01`](https://github.com/datawhalechina/cpp-llm-engine/blob/main/exercises/foundation/problems/fq01_move_buffer.cpp) | 仅移动缓冲区 | [F01](https://github.com/datawhalechina/cpp-llm-engine/blob/main/source/foundation/01_cxx_basics.md) |
| [`FQ02`](https://github.com/datawhalechina/cpp-llm-engine/blob/main/exercises/foundation/problems/fq02_tensor_shape.cpp) | 形状与元素数量 | [F06](https://github.com/datawhalechina/cpp-llm-engine/blob/main/source/foundation/06_data_structure_algorithm_basics.md) |
| [`FQ03`](https://github.com/datawhalechina/cpp-llm-engine/blob/main/exercises/foundation/problems/fq03_tensor_view.cpp) | 借用视图 | [F06](https://github.com/datawhalechina/cpp-llm-engine/blob/main/source/foundation/06_data_structure_algorithm_basics.md) |
| [`FQ04`](./problems/fq04_cmake_ctest/README.md) | CMake 与 CTest | [F02](https://github.com/datawhalechina/cpp-llm-engine/blob/main/source/foundation/02_cmake_build_basics.md) |
| [`FQ05`](https://github.com/datawhalechina/cpp-llm-engine/blob/main/exercises/foundation/problems/fq05_debug_safe_buffer.cpp) | 安全读取数组 | [F04](https://github.com/datawhalechina/cpp-llm-engine/blob/main/source/foundation/04_debugging_testing_basics.md) |
| [`FQ06`](https://github.com/datawhalechina/cpp-llm-engine/blob/main/exercises/foundation/problems/fq06_cpu_matmul.cpp) | CPU 矩阵乘法 | [F06](https://github.com/datawhalechina/cpp-llm-engine/blob/main/source/foundation/06_data_structure_algorithm_basics.md) |
| [`FQ07`](https://github.com/datawhalechina/cpp-llm-engine/blob/main/exercises/foundation/problems/fq07_token_queue.cpp) | 词元队列 | [F10](https://github.com/datawhalechina/cpp-llm-engine/blob/main/source/foundation/10_concurrency_basics.md) |
| [`FQ08`](https://github.com/datawhalechina/cpp-llm-engine/blob/main/exercises/foundation/problems/fq08_mini_tensor.cpp) | 共享存储与切片 | [F01](https://github.com/datawhalechina/cpp-llm-engine/blob/main/source/foundation/01_cxx_basics.md)、[F08](https://github.com/datawhalechina/cpp-llm-engine/blob/main/source/foundation/08_pytorch_to_cpp_bridge.md) |
| [`FQ09`](https://github.com/datawhalechina/cpp-llm-engine/blob/main/exercises/foundation/problems/fq09_request_state.cpp) | 请求状态 | [F10](https://github.com/datawhalechina/cpp-llm-engine/blob/main/source/foundation/10_concurrency_basics.md) |
| [`FQ10`](https://github.com/datawhalechina/cpp-llm-engine/blob/main/exercises/foundation/problems/fq10_vector_add.cpp) | 向量加法 | [F03](https://github.com/datawhalechina/cpp-llm-engine/blob/main/source/foundation/03_cuda_environment_basics.md)、[F07](https://github.com/datawhalechina/cpp-llm-engine/blob/main/source/foundation/07_cuda_common_libraries.md) |
| [`FQ11`](https://github.com/datawhalechina/cpp-llm-engine/blob/main/exercises/foundation/problems/fq11_request_queue.cpp) | 有界请求队列 | [F10](https://github.com/datawhalechina/cpp-llm-engine/blob/main/source/foundation/10_concurrency_basics.md) |
| [`FQ12`](https://github.com/datawhalechina/cpp-llm-engine/blob/main/exercises/foundation/problems/fq12_raii_workspace.cpp) | 临时工作区 | [F01](https://github.com/datawhalechina/cpp-llm-engine/blob/main/source/foundation/01_cxx_basics.md)、[F09](https://github.com/datawhalechina/cpp-llm-engine/blob/main/source/foundation/09_minimal_cpp_cuda_project.md) |
| [`FQ13`](https://github.com/datawhalechina/cpp-llm-engine/blob/main/exercises/foundation/problems/fq13_shape_aware_batch.cpp) | 批次布局 | [F06](https://github.com/datawhalechina/cpp-llm-engine/blob/main/source/foundation/06_data_structure_algorithm_basics.md) |
| [`FQ14`](https://github.com/datawhalechina/cpp-llm-engine/blob/main/exercises/foundation/problems/fq14_step_scheduler.cpp) | 单步调度器 | [F10](https://github.com/datawhalechina/cpp-llm-engine/blob/main/source/foundation/10_concurrency_basics.md) |
| [`FQ15`](https://github.com/datawhalechina/cpp-llm-engine/blob/main/exercises/foundation/problems/fq15_kv_block_pool.cpp) | K/V 块池 | [F06](https://github.com/datawhalechina/cpp-llm-engine/blob/main/source/foundation/06_data_structure_algorithm_basics.md) |
| [`FQ16`](https://github.com/datawhalechina/cpp-llm-engine/blob/main/exercises/foundation/problems/fq16_prefill_decode_state.cpp) | 预填充与解码阶段 | [F10](https://github.com/datawhalechina/cpp-llm-engine/blob/main/source/foundation/10_concurrency_basics.md) |
| [`FQ17`](./problems/fq17_minimal_project/README.md) | 最小引擎工程 | [F05](https://github.com/datawhalechina/cpp-llm-engine/blob/main/source/foundation/05_oop_and_design_basics.md)、[F09](https://github.com/datawhalechina/cpp-llm-engine/blob/main/source/foundation/09_minimal_cpp_cuda_project.md) |
| [`FQ18`](https://github.com/datawhalechina/cpp-llm-engine/blob/main/exercises/foundation/problems/fq18_numerical_evidence.cpp) | 数值比较与 Softmax | [F11](https://github.com/datawhalechina/cpp-llm-engine/blob/main/source/foundation/11_numerical_validation.md) |
| [`FQ19`](https://github.com/datawhalechina/cpp-llm-engine/blob/main/exercises/foundation/problems/fq19_transaction_rollback.cpp) | 事务回滚 | [F04](https://github.com/datawhalechina/cpp-llm-engine/blob/main/source/foundation/04_debugging_testing_basics.md) |
| [`FQ20`](https://github.com/datawhalechina/cpp-llm-engine/blob/main/exercises/foundation/problems/fq20_device_pipeline.cpp) | 设备流水线状态 | [F12](https://github.com/datawhalechina/cpp-llm-engine/blob/main/source/foundation/12_cuda_resource_lifecycle.md) |
| [`FQ21`](https://github.com/datawhalechina/cpp-llm-engine/blob/main/exercises/foundation/problems/fq21_paired_benchmark.cpp) | 配对性能实验 | [F13](https://github.com/datawhalechina/cpp-llm-engine/blob/main/source/foundation/13_performance_measurement.md) |
| [`FQ22`](https://github.com/datawhalechina/cpp-llm-engine/blob/main/exercises/foundation/problems/fq22_bounded_worker.cpp) | 有界工作线程 | [F10](https://github.com/datawhalechina/cpp-llm-engine/blob/main/source/foundation/10_concurrency_basics.md) |
| [`FQ23`](https://github.com/datawhalechina/cpp-llm-engine/blob/main/exercises/foundation/problems/fq23_memory_pipeline.cpp) | 内存流水线 | [F13](https://github.com/datawhalechina/cpp-llm-engine/blob/main/source/foundation/13_performance_measurement.md) |

## 参考与选做

运行需要 C++17 编译器、Bash 和 GNU `timeout`；FQ04、FQ17 还需要 CMake 3.20+。

题目在 `problems/`，参考答案在 `solutions/`，独立测试在 `tests/`。同一套测试分别检查参考答案和你的实现。需要内存检查时，在作答命令前加 `FOUNDATION_ANSWER_SANITIZERS=1`；相关原理见 [F04](https://github.com/datawhalechina/cpp-llm-engine/blob/main/source/foundation/04_debugging_testing_basics.md)。

FQ10 的[向量加法计算核](https://github.com/datawhalechina/cpp-llm-engine/blob/main/exercises/foundation/extensions/fq10_vector_add.cu)与 FQ23 的[异步内存传输](https://github.com/datawhalechina/cpp-llm-engine/blob/main/exercises/foundation/extensions/fq23_memory_pipeline.cu)为 CUDA 选做，需要 GPU 并单独验证。
