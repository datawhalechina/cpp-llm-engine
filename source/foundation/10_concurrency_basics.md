# F10 进程、线程与同步异步基础

推理服务同时涉及网络连接、请求状态、CPU Worker、GPU stream 和模型批次。它们都可能被称为“并发”，但共享的数据和完成信号不同。进入 Chapter08 和 Chapter10 前，先学会判断：代码在哪个执行单元运行，谁能同时访问状态，调用者何时得到结果。

## 进程与线程共享什么

进程拥有独立地址空间。两个进程默认不能直接读写同一份 C++ 对象，需要使用 IPC、共享内存或网络传递数据。线程位于同一进程内，可以共享模型权重和服务状态，但也可能同时修改同一容器，因此需要明确所有权和同步方式。

| 执行单元 | 默认共享 | 主要代价 | 教程中的位置 |
| --- | --- | --- | --- |
| 进程 | 不共享普通地址空间 | IPC、序列化、独立故障与内存 | Chapter10 成熟框架对照 |
| 线程 | 共享进程内存 | 数据竞争、锁和线程调度 | Chapter10 `RequestWorkerPool` |
| CUDA stream | 共享设备与显存，队列内有序 | Event、同步点和资源生命周期 | `code/cuda`、Chapter09 |

只读模型权重适合共享；Request、Context、Sampler 状态和 K/V 所有权通常按请求隔离。多个线程能看到同一个对象，不表示它可以被并发修改。

## 同步调用与异步工作

同步调用在返回前完成调用者需要的结果。异步调用先登记工作，完成结果稍后通过 future、callback、event 或队列出现。“同步/异步”描述完成通知方式，“串行/并行”描述工作是否同时执行，两组概念不能互相替代。

| 场景 | 调用返回时发生了什么 | 学习者要检查什么 |
| --- | --- | --- |
| 同步 CPU 函数 | 结果或错误已经可见 | 返回值、异常和对象状态 |
| CPU Worker 线程 | 主线程等待 `join()` 后收集结果 | 输入是否隔离、异常怎样回到请求 |
| CUDA 异步提交 | 工作可能仍在设备队列中 | stream 顺序、Event 和 buffer 生命周期 |
| SSE 写回 | 每次写入同步返回结果，整个请求持续多次写入 | 断连、背压、词元顺序和终态 |

异步不等于更快。它先改变控制流和资源生命周期；只有可重叠的工作足够多，并且同步点没有把重叠抵消时，才可能提高吞吐。

## 互斥、队列与单线程状态机

![任务提交、同步与完成关系](../assets/diagrams/foundation-concurrency-lifecycle.svg)

共享状态最容易从一个明确规则开始：只有一个线程修改状态，其他线程通过队列提交事件。另一种做法是在每次访问共享对象前加互斥锁。锁能阻止数据竞争，但如果整个模型执行期间都持锁，请求仍然串行。

```text
连接线程 --RequestEvent--> 单线程 ServiceCore --StepBatchPlan--> 模型执行
                ^                    |
                |-----完成事件--------|
```

当前 Chapter10 的 cpp-httplib Transport 使用互斥锁串行调用 `HttpAdapter` 和 `ServiceCore`。`RequestWorkerPool` 可以在线程中重叠独立 Context，Chapter08 Tensor Batch 则把多请求激活交给一次模型调用；三者解决的问题不同。

## Lambda 回调与捕获生命周期

Lambda 是可以在表达式中创建的可调用对象。`[token]` 复制捕获值，`[&queue]` 借用已有对象，`[this]` 捕获指向当前对象的指针。`std::function<Result(Args...)>` 可以保存满足该调用签名的函数或 Lambda，教程用它表达分词器、词元回调、时钟和权重提供器。

```cpp
std::function<int()> make_task(int token) {
  return [token] { return token + 1; };
}
```

返回的任务保留自己的 `token` 副本，因此函数返回后仍可调用。若改成引用捕获局部变量，函数返回后借用就会失效。异步服务中的回调可能晚于提交函数结束才执行；引用捕获和 `this` 捕获都要求原对象存活到任务结束，复制一个裸指针也不会延长所指对象的生命周期。

条件变量的谓词通常借用队列和停止标志，因为等待过程仍在拥有这些成员的对象内执行，并由锁保护。跨作用域保存的任务则需要单独安排所有权和停止流程。

## 原子计数与异步结果

`std::atomic<T>` 让指定变量上的读写或读改写成为原子操作。Chapter10 的 Worker 用原子任务下标分配下一项工作，多个线程各取不同编号；队列、请求状态与资源计数之间的整体一致性仍需要锁或状态拥有者协调。原子变量不是“整个对象自动线程安全”的声明。

`std::promise<T>` 由工作方设置一次结果或异常，`std::future<T>` 由调用方等待并取得该结果。Chapter10 的请求准备收集器让提交方取得 future，后台完成预处理后满足 promise；调用 `get()` 时取得结果，后台设置的异常也可在这里重新抛出。检查 future 就绪只回答这次结果是否可取，`join()` 则等待线程本身结束，二者管理的完成范围不同。

## 条件变量与 Worker 停止

条件变量让 Worker 在“没有任务”时休眠，并在提交任务或请求停止时被唤醒。等待必须使用谓词重新检查共享状态，因为唤醒本身不表示队列一定非空：

```cpp
work_ready.wait(lock, [&] { return stopping || !queue.empty(); });
```

队列、停止标志和终态记录由同一互斥锁保护。Worker 从队列取出任务后释放锁，再执行任务；否则一次耗时模型调用会阻塞提交、取消和终态查询。任务完成后重新加锁，只记录一次完成、失败或取消终态。

停止顺序是：停止接收新任务，设置停止标志，唤醒等待线程，处理约定范围内的已接收任务，最后由所有者调用 `join()`。析构函数可以复用幂等停止流程，避免对象销毁后后台线程继续访问成员。

服务等待通常还需要截止时间。`condition_variable::wait_for` 可以限制调用线程等待终态的时长，但超时返回不等于后台计算已经停止。服务层应另外记录取消或超时状态，让 Worker、Scheduler 和 K/V 管理在安全点观察并完成资源释放。

## 验证与练习

先完成 [`FQ07 Token Queue`](https://github.com/datawhalechina/cpp-llm-engine/blob/main/exercises/foundation/problems/fq07_token_queue/README.md) 和 [`FQ11 Request Queue`](https://github.com/datawhalechina/cpp-llm-engine/blob/main/exercises/foundation/problems/fq11_request_queue/README.md)，检查 FIFO、容量、取消和失败路径；再完成 [`FQ22 Bounded Worker`](https://github.com/datawhalechina/cpp-llm-engine/blob/main/exercises/foundation/problems/fq22_bounded_worker/README.md)，把队列接入真实线程、条件变量和终态记录。随后运行：

```bash
bash code/chapter10_serving/scripts/run.sh
```

`chapter10_async_service_test` 证明网络线程可以提交请求并等待后台事件，`chapter10_request_worker_test` 证明两个独立 Request/Executor 可以在线程中重叠，`chapter10_service_core_test` 证明多请求状态和 Tensor Batch 由 Scheduler 组织。完成后应能解释“多个连接”“异步事件循环”“多个工作线程”“多个 running 请求”和“一次 Tensor Batch”为什么不是同一件事。
