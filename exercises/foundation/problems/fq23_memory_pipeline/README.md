# FQ23 Memory Pipeline

## 任务

实现一条 CPU 内存流水线：参考路径为每行创建临时缓冲并逐行传输，候选路径把多行写入持久化 Workspace 后一次传输。两条路径输出相同连续结果，同时记录分配、打包、传输和额外峰值内存指标。

## 完成标准

- 拒绝空输入、空行和宽度不一致的行。
- 逐行路径记录每行一次逻辑分配和一次传输。
- 打包路径只在 Workspace 容量不足时增长，并在较小的下一轮复用容量。
- 两条路径的输出和传输字节数相同。
- 指标分别记录逻辑分配、打包字节、传输调用、传输字节和额外峰值存活字节。
- 测试只断言可观察成本变化，不断言候选路径在所有机器上更快。

## 验证

复制并完成 starter 后，先运行自己的答案：

```bash
cp -r exercises/foundation/problems/fq23_memory_pipeline/starter /tmp/fq23-answer
bash scripts/workflows/check_foundation_answer.sh /tmp/fq23-answer/main.cpp
```

运行 `bash exercises/foundation/run_all.sh`，重点检查 `fq23_memory_pipeline` 的输出一致性、指标和 Workspace 复用。

CUDA 选做部分需要 CUDA Toolkit 和 NVIDIA GPU：完成 `starter/main.cu`，把 CPU `TransferSink` 替换为 Pinned Host Buffer、异步 H2D 和 Event 保护的复用槽位，然后运行：

```bash
nvcc -std=c++17 exercises/foundation/problems/fq23_memory_pipeline/starter/main.cu \
  -o /tmp/fq23-cuda
/tmp/fq23-cuda
```

选做验证应比较逐行 `cudaMemcpyAsync` 与单次打包传输的调用数和字节数，检查设备结果一致，并确认 Event 完成前槽位不能被覆盖。性能结论使用 Chapter09 的配对实验方法另行验证。

## 提示

- L0：先把每行复制到临时 `vector`，再交给记录调用数与字节数的传输端。
- L1：让 Workspace 只增长不缩小；当前输入只使用前 `element_count` 个元素。
- L2：打包减少传输调用，但会保留整批 Workspace；两个指标都要报告。
- L3：CUDA 选做使用 `cudaMallocHost`、`cudaMemcpyAsync` 和 `cudaEventQuery` 表达固定页主机内存、异步传输与安全复用边界。

## 主线映射

对应 [`Chapter02 内存布局与复用`](/chapter02_tensor_ops/04_memory_layout_and_reuse)、[`Foundation 性能测量`](/foundation/13_performance_measurement)、[`Foundation CUDA 资源`](/foundation/12_cuda_resource_lifecycle) 和 [`Chapter09 流水线优化`](/chapter09_performance/next/06_pipeline_optimization)。
