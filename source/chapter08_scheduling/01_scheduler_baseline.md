# 08.1 从调度规则和固定轮转开始

单请求生成核心能推进一个请求，Chapter07 能为请求提供可提交的 K/V 位置。调度器决定当前执行机会交给谁，并把选择结果交给生成运行时；它只组织执行，不计算 logits，也不保存 K/V 数值。

## 调度相关工作怎样分层

服务、缓存和设备执行都影响请求何时得到结果，但它们决定的事情不同：

| 部分 | 决定什么 | 主要归属 |
| --- | --- | --- |
| 服务准入 | 请求能否进入系统，留在等待集合还是进入运行集合 | Chapter10 服务核心 |
| 单步选择 | 本步选择哪些预填充或解码请求，各处理多少词元 | Chapter08 计划器与策略 |
| 资源事务 | 为候选预留多少 K/V 容量，成功后提交，失败后回滚或裁剪 | Chapter08 编排，Chapter07 管理资源 |
| 执行批次 | 将请求转换为词元、位置、请求编号和 K/V 写入位置，组织模型批调用 | Chapter08 与模型执行器 |
| 设备执行 | 执行流、工作区、计算核和完成事件怎样运行 | CPU/CUDA 后端 |

Chapter08 负责中间三项：读取服务核心提供的运行集合，调用缓存接口和模型执行器。网络队列由服务层管理，模型权重与设备资源由模型及后端管理。本章的重叠计划校验研究提前准备的计划是否仍然有效，设备计算与调度并行的实现需另外验证。

## 调度器读取和产生什么

`ScheduledRequest` 保存请求、采样器、Executor 和调度元数据的引用。`Request` 类型由 Chapter06 定义，对象由调用方持有；服务路径中 ServiceCore 负责请求进入和退出运行集合。

| 对象 | 用途 | 状态所有者 |
| --- | --- | --- |
| `request_id` | 连接请求、输出事件和缓存页表 | Chapter10 ServiceCore |
| `Request` | 阶段、Prefill 进度和生成结果 | 调用方持有，Chapter06 定义类型 |
| `Sampler`、`Executor` | 采样与请求专属模型 Context | Chapter06 模型执行路径 |
| `SchedulingMetadata` | 基础优先级和入队序号 | Chapter08 策略调用方 |
| `StepBatchPlan` | 本步选择谁、处理多少词元 | Chapter08 Planner，只读产生 |
| `StepBatchStats` | 实际推进、延后和生成数量 | Chapter08 执行阶段 |

## Round-robin 提供比较基线

固定轮转按输入顺序推进可运行请求。它没有词元预算、分块 Prefill 和缓存容量判断，但顺序稳定，适合先验证多请求隔离和流式事件归属。

```python
while any_progress:
    any_progress = False
    for item in scheduled_requests:
        if item.request is invalid or terminal:
            continue
        before = item.request.generated_size
        runtime.decode_one(item.request, item.sampler, item.executor)
        if item.request.generated_size > before:
            emit(item.request_id, item.request.newest_token)
            any_progress = True
```

| 场景 | 固定轮转动作 | 可观察结果 |
| --- | --- | --- |
| 请求可运行 | 推进一步 | 最多产生一个新词元 |
| 请求已终止 | 跳过 | Context 和输出不再变化 |
| Executor 失败 | Request 进入失败终态 | 不产生占位词元 |
| 一整轮无进展 | 退出 | 避免空转 |

## 验证基线

```bash
cmake -S code/chapter08_scheduling -B /tmp/cpp-llm-chapter08-baseline \
  -DCMAKE_BUILD_TYPE=Release
cmake --build /tmp/cpp-llm-chapter08-baseline \
  --target chapter08_scheduler_test -j2
ctest --test-dir /tmp/cpp-llm-chapter08-baseline \
  -R '^chapter08_scheduler_test$' --output-on-failure
```

| 通过条件 | 对应意义 |
| --- | --- |
| 终态请求不再执行 | 生命周期状态唯一 |
| Executor 失败不采样 | 错误不会伪造输出 |
| 回调携带正确请求 ID 和步号 | 多请求输出不串线 |
| 顺序与批量教学结果一致 | 后续优化不改变逐请求语义 |
