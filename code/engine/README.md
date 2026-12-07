# 推理引擎纵向集成层

`code/engine` 把本教程的 CPU 主线和可选 CUDA 后端连接成真实模型纵向闭环。它负责装配 Model、Executor、Runtime、Scheduler 与 ServiceCore；Chapter00 的 llama.cpp 基线继续承担外部参考结果。

## 对象与所有权

| 概念 | 代码角色 | 生命周期与所有权 |
| --- | --- | --- |
| 模型（Model） | 真实 CPU/CUDA Model | 长期复用，保存配置和共享只读权重 |
| 执行器工厂（Factory） | Llama、Qwen、DeepSeek 的 CPU/CUDA Factory | 长期复用，共享 Model、块池或批量工作区，并创建请求执行器 |
| 请求执行器（Executor） | `RequestModelExecutor` 实现 | 每个请求独立，把 Prefill/Decode 转交给 Model 和 Context |
| 模型执行上下文（Context） | CPU/CUDA Context | 每个请求独立，保存或绑定位置、分层 K/V 和后端状态 |
| 批量工作区（Batch Workspace） | CUDA batch workspace | Factory 共享，只保存可复用临时张量，不保存请求历史 |

Factory 的名称表示它负责按统一规则创建和装配 Executor，而不是执行调度。Context 在这里特指请求运行状态对象，不等同于模型的上下文窗口容量。

## 启动参数与内部配置

可执行程序负责把命令行和环境默认值转换为类型化配置，Engine 内部不解析 `argv`。统一数据流为 `CLI -> Options/枚举 -> Factory -> Executor/Context -> Backend`。构建期开关继续由 CMake 管理，请求级生成参数进入 `GenerationConfig`，benchmark 的 batch 和迭代次数只属于负载。

实现选择应满足三项条件：候选仍受维护、已通过正确性门禁、存在清晰的类型化枚举。未知值必须在加载模型前失败，程序应打印最终生效配置。实验编号、结果目录和优化名称只用于登记证据，不得隐式切换实现。

## 资产总览

| 资产 | 作用 |
| --- | --- |
| `include/` | 教学 Engine、Tokenizer 适配器，以及 Llama、Qwen、MoE、DeepSeek 的 CPU/CUDA 执行器工厂接口 |
| `src/` | prompt、Tokenizer backend、真实模型 Runtime/Batch 适配与服务装配 |
| `tests/` | Engine、真实模型、批处理、生成与 ServiceCore 的分层集成测试 |
| `EmbeddingRequestExecutor` | 预计算 text/visual embedding -> Chapter06 每请求执行器 |
| `CudaEmbeddingBatchRunner` | 多个 embedding 请求 Context -> CUDA 批量 Decode |
| `examples/` | First Success、真实生成/服务/HTTP smoke 和真实服务 benchmark |
| `scripts/run.sh` | 默认隔离构建、demo 和 CTest 入口 |
| `scripts/run_real_serving_benchmark.sh` | 可选 TinyLlama 双请求 Release benchmark |
| `scripts/run_real_batch_benchmark.sh` | 可选 TinyLlama sequential/scalar Linear batch 配对 benchmark，并输出 Chapter08 可消费的分段计时 |
| `scripts/run_real_decoder_profile.sh` | 可选 TinyLlama Decoder 子阶段计时与结果归档 |
| `scripts/run_real_http_server.sh` | 启动真实 TinyLlama HTTP server，或以 `--check` 执行 curl 闭环 |
| `scripts/run_deepseek_v2_lite_http_server.sh` | 启动 DeepSeek-V2-Lite HTTP server，或执行本地 Completion/SSE 回环 |
| `scripts/run_deepseek_v2_lite_cuda_http_server.sh` | 用文本请求验收 DeepSeek CUDA、真实 Tokenizer、分页 MLA 与 HTTP/SSE |
| `CMakeLists.txt` | CPU 集成构建，以及显式启用的 CUDA Model、Runtime、Batch 和 Serving 目标 |

## 运行与验证

```bash
cmake -S code/engine -B code/engine/build
cmake --build code/engine/build
code/engine/build/cpp_llm_engine_demo --prompt "hello" --max-new-tokens 4
ctest --test-dir code/engine/build --output-on-failure
```

默认构建使用 toy config、toy tokenizer 和教学 decoder，适合快速回归接口与状态机。可选真实路径读取 TinyLlama GGUF，执行真实 tokenizer、22 层 CPU Decoder、greedy sampling 和 detokenize；真实服务 smoke 使用 3-token step budget 验证 append-prefill、双请求隔离和 Block KV 回收，但不代表生产并发性能。

启用 CUDA 后，`code/model` 会把 Chapter01 的 host 权重上传为 Model 共享的 GPU 只读权重，并为请求创建独立 Context。默认模型和 CUDA Toolkit 位于教程推荐路径时，只需运行：

```bash
bash code/engine/scripts/run_real_cuda_first_layer.sh
```

模型或 Toolkit 位于其他位置时，通过 `CPP_LLM_ENGINE_MODEL_PATH` 和 `CUDA_HOME` 覆盖；需要保留构建目录排查问题时设置 `CUDA_REAL_LAYER_BUILD_DIR`。该入口快速验收单 token、单层。继续运行下面的命令，会用同一 embedding 核对 CPU/CUDA 的 2 层与完整 22 层 hidden 和分层 K/V：

```bash
bash code/engine/scripts/run_real_cuda_decoder.sh
```

完整 Decoder 对照用于定位 hidden 与分层 K/V。继续运行 Runtime 入口，会从固定 token prompt 开始执行 CUDA embedding、22 层 Decoder、final norm、LM Head 和 greedy decode：

```bash
bash code/engine/scripts/run_real_cuda_runtime.sh
```

Qwen3 使用相同 Model、Factory、Executor 和 Runtime 接口，模型元数据会自动选择 28 层、Q/K Norm、NeoX RoPE 和非对称 Q/KV 投影。按首层、全层、Runtime 的顺序运行，便于把结构错误定位在最小阶段：

```bash
bash code/engine/scripts/run_qwen3_cuda_first_layer.sh
bash code/engine/scripts/run_qwen3_cuda_decoder.sh
bash code/engine/scripts/run_qwen3_cuda_runtime.sh
bash code/engine/scripts/run_qwen3_cuda_generation.sh
bash code/engine/scripts/run_qwen3_cuda_serving.sh
```

Qwen3 Runtime 入口同时检查确定性生成、双请求 Tensor Batch、持久化工作区、分页 K/V 和 Radix 前缀复用。真实文本入口继续接入 llama.cpp Tokenizer，并用 CPU 路径已经登记的 `11 358 1366 311` 核对 CUDA 输出。服务入口复用同一 Factory，并已通过 Completion、SSE、取消、超时、批量调度和终态资源归零验收。

继续运行真实文本入口，会使用与 CPU Engine 相同的 llama.cpp tokenizer，并核对四个生成 token：

```bash
bash code/engine/scripts/run_real_cuda_generation.sh
```

最后把同一个执行器工厂注入 Chapter10，验证同步 Completion、SSE、取消、超时和终态资源释放：

```bash
bash code/engine/scripts/run_real_cuda_serving.sh
```

当前 CUDA 执行器工厂已实现 Chapter08 `ExecutorBatchRunner`。Decode batch 把多个请求上下文的 hidden 打包为批量 Tensor，共享 RMSNorm、QKV/输出投影、FFN 和 LM Head；RoPE 使用每请求位置，Attention 根据 Context 访问连续 K/V 或各自页表映射的分页 payload。Runner 正常返回失败时恢复模型 Context，错误 position、请求绑定或未预留槽位在执行前拒绝；模型成功后的采样或页表提交异常则由 Chapter08 终止整组请求并清理外部缓存，不能当作 Context 可重试的完整回滚。

连续和分页 CUDA Executor 的完整 prompt 都使用 `RealLlamaCudaContext::prefill_tokens()`，在请求级持久 Prefill workspace 中执行批量 embedding、多层 Tensor Prefill 和最终 logits；后续生成仍逐 token Decode。分页路径先按 BlockTable 预留整个 chunk，逐层写入共享设备 payload，并用多 Query 因果 Attention 直接读取离散物理块；完整 chunk 成功后才提交位置，失败则裁剪回调用前状态。

`RealLlamaCudaExecutorFactory::set_attention_mode()` 可在创建请求执行器前选择三阶段或融合在线 Attention。默认值保持三阶段；Chapter09 的 EXP-GPU-04 表明融合实现已通过端到端正确性，但两轮真实 Prefill/Decode 中位数没有稳定收益，因此该开关用于教学 A/B 和继续调优，不代表生产默认策略。

Chapter09 的真实 Attention 入口将命令行 `--attention-path three-stage|fused-online` 转换为 `CudaAttentionMode`；量化 GEMV 实验同样把 `--gemv-path fixed-four|adaptive` 转换为 `CudaQuantizedGemvMode`。Factory 把类型化策略下发给请求 Context 和持久化 batch workspace，字符串不会进入 Model 或 kernel。Attention 的 `compare` 会在同一进程中核对两条路径；GEMV 使用独立进程和交错执行顺序，避免时钟与热状态固定偏向其中一条路径。

`real_tinyllama_cuda_adaptive_gemv_matrix` 复用同一个 Factory 和模型权重，按单元重新创建请求 Context。Prefill 后先通过 Chapter07 事务接口为完整 Decode 区间预留分页块，再开始计时；每次批量 Decode 成功后统一提交控制面的 token count，然后进入下一步。这与 Chapter08 调度器“先 reserve、执行成功后 commit”的契约一致，也能覆盖上下文恰好填满物理块的边界。多步 Decode 持续更新 token、position 和分页 K/V，最后比较顺序执行与 Tensor Batch 的 logits。命令行只定义负载，路径仍通过 `CudaQuantizedGemvMode` 下发。

EXP-GPU-16 使用该入口覆盖 batch 1/2、上下文 `16/128` 和 Decode `1/8` 步。Adaptive 在 batch 1 的 Tensor Batch 延迟降低约 `18.4%`～`23.1%`，在 batch 2 降低约 `12.9%`～`14.7%`；两轮反向执行顺序下全部 logits 最大误差为 `0`。该结果只支持当前小 batch、Q4_K TinyLlama 和 RTX 5070 Ti Laptop 环境，不直接外推其他模型或设备。

执行器工厂按精确 batch size 缓存 `RealLlamaCudaBatchWorkspace`，复用 stream、cuBLAS handle、embedding rows、批量 hidden/logits 和 Decoder 中间 Tensor。同一工厂的批量调用由互斥锁串行保护；请求级位置和页表仍归各模型执行上下文所有，不进入 workspace。真实 Runtime 与 Service 测试覆盖双请求分页 batch、预留/提交分离、失败不推进和终态释放；融合在线分页 Attention 已有显式候选。跨 batch size 容量复用和同一工厂并发 batch 仍属后续扩展。Socket 验收由具体模型与 Transport 的组合入口证明，不能把一个模型的网络结果推广到 SmolVLM 图片服务。

`EmbeddingRequestExecutor` 接收 Core `DecoderEmbeddingSequence` 和每请求 `DecoderExecutionContext`，把预计算 embedding 适配为 Chapter06 `RequestModelExecutor`。Request 中的 prompt position 只承担序列长度和调度计数，真实 hidden values 由 Context 消费；prefill 成功后适配器立即释放 embedding storage，decode 继续使用同一 Context 和既有 KV 生命周期。`decoder_context()` 返回不转移所有权的底层 Context 指针，供类型匹配的 `ExecutorBatchRunner` 校验位置并执行批量 Decode；Context 的生命周期仍由 Executor 管理。`CudaEmbeddingBatchRunner` 实现该交接，按 batch 大小缓存工作区并调用真实 Llama CUDA batch。默认测试用合成 Context 验证 Runtime 生成、长度校验、错误传播、类型交接点与释放，不要求多模态模型文件。

等长图文请求还可以显式选择 `PackedEqualLength` Prefill。Runner 把 `B` 个长度为 `T` 的嵌入序列打包为 `[B*T,D]`，共享 Linear 与 FFN；每个请求独立追加 K/V，并按请求执行多查询因果 Attention。模型成功后一次提交所有 Context，任一路径失败则把全部 Context 裁剪回批次开始位置。工作区按 `(batch,tokens_per_request)` 复用。Chapter09 的双请求实验显示该路径仍比串行 Context Prefill 慢约 `7.7%`～`11.7%`，因此 `Adaptive` 当前选择串行路径，Packed 作为正确性和性能研究入口保留。

批执行错误保留原始原因，并标注 Prefill 准备、Packed Prefill 执行、Decode 工作区或 Decode 执行阶段。请求校验错误包含请求编号，位置错误同时包含预期与实际位置。SmolVLM 真实服务验收用重复执行器、重复请求编号、错误长度和错误位置检查拒绝行为：输出、嵌入和 Context 保持原状，失败调用不计入成功次数，随后使用相同执行器完成正常批执行。运行命令与进程内重复验收见[多模态代码说明](../multimodal/README.md)。

共享模型验收通过 `--service-rounds` 让同一 Runner 连续处理多批请求。每批更换请求编号并创建新 Executor/Context，弱引用检查旧 Executor 已释放；同形状的 Prefill/Decode 工作区数量保持固定，服务计数按累计请求数校验。它与 `--validation-runs` 的整轮重建检查互补，前者检查跨批状态复用，后者检查模型与服务反复创建、销毁。

`embedding_request_service_test` 将同一个适配器注入 Chapter10 `HttpAdapter`。同步 completion 与真实 `ResponseWriter` SSE 都生成 `[2,4]`；压力段连续执行 32 个成功请求、8 个 prefill 失败请求，再覆盖客户端断开和 deadline 超时。每次终态后都检查 Context 析构、inflight 归零以及 accepted 与 completed/failed/cancelled/timed_out/released 计数。该测试固定服务复用契约，不解析图片 HTTP body，也不代替真实 SmolVLM 服务 benchmark。

提前 EOS 使用确定性的合成 Context：生成上限固定为 8，分别在第 1、2、5 个词元输出 EOS，覆盖同步/异步调度与 Completion/SSE 共 12 个请求。长度为 3 的嵌入输入生成 `G` 个词元（含 EOS）后，要求 Prefill 一次、Decode 为 `G-1` 次、最终位置为 `3+G-1`。SSE 逐个检查词元与 step，EOS 后不再出现词元事件；每次请求结束都检查 Executor 弱引用失效、Context 析构及累计计数，随后在同一服务上继续处理下一请求。该测试进入默认 CPU 测试，不需要碰运气等待真实模型生成 EOS，也不代表已验证真实 CUDA 模型的 EOS 数值路径。

交错验收复用一个容量为 2 的 `ServiceCore`，运行 8 轮、32 个请求。每轮输入长度依次为 `1/7/2/6`，在第 `1/5/2/4` 个输出词元遇到 EOS；先提交前两者，短请求结束后补入第三个，第三个在原长请求结束前完成，再补入第四个。测试用不同非 EOS 词元区分请求，核对完整序列、`P+G-1` 位置、每个执行器实际释放以及累计 96 个生成词元。本场景逐步调度合成 Context，明确要求 `model_batch_calls=0`，验证的是连续调度语义，不是实际 CUDA 工作区或显存压力。

真实 CUDA 的可选验收位于 `code/multimodal/examples/cuda_embedding_mixed_validation.h`：三个不同长度 embedding 前缀各有 CPU 生成参考，共用同一 Model、Runner 和 ServiceCore。取消一个已有两词元输出的请求后，先让剩余请求独立 Decode，再补入新 Context，实际覆盖 batch 2 与 1 的工作区复用。`workspace_reported_bytes()` 汇总现有模型工作区字节口径，`row_pointer_table_count()` 单独统计缓存表数量，均在 Runner 锁内读取；请求 K/V、行指针表设备字节及其他 GPU 对象不计入前一个数值。设备剩余显存只作为全局观测值记录，不能替代这些对象级指标。

一张行指针表保存一次行打包或拆回操作所需的设备地址列表；因此表数量衡量的是地址缓存条目，不是请求数量或生成词元数量。观察重复请求时，应同时记录工作区形状、容量和表数量，才能区分新增形状的正常缓存与重复形状下的继续增长。

混长验收可在统一容量与按请求容量之间显式选择。后者用 `输入行数 + 生成预算` 创建每个 CUDA Context，核对实际容量，再通过同一个 Runner 执行不同位置的 Decode；Runtime 保留最大请求的准入上界。容量选择只影响验收中的请求分配，不修改生产 Factory、默认 Attention 或工作区缓存策略。

完整 HTTP 问题验收在请求准备前分别构造 CPU Decoder 参考，Service Runtime 的准入上界取两种完整输入中的最大预算，每个 Context 仍按自身长度分配。测试以 `shared_ptr` 别名构造保留真实 `EmbeddingRequestExecutor` 指针，控制块则拥有一个观察对象；因此 Runner 的类型识别保持原样，最后一次请求引用释放时可记录 Context 最终位置，再销毁执行器。观察记录只保存数值，跨线程写入的释放标记和最终位置使用原子变量，避免诊断代码本身引入竞争。此机制只用于验收，不修改服务协议或生产执行器生命周期。

不同图片验收保持问题文本相同，按解码后的尺寸和像素识别输入，再将每份批量视觉输出与各自串行 CUDA 参考比较。这样可以在语言模型执行前发现图片槽位拆回错误；CPU Decoder 参考继续核对后续 Packed Prefill、Decode 和响应归属。该模式复用同一套请求释放观察，不给 Engine 增加图片识别职责。

混合生命周期验收在两份完整嵌入上运行独立的 ServiceCore。Runtime 使用测试指定停止词元，使短请求正常结束、长请求继续，再加入新 Context；后续交替检查补位请求正常完成与取消。每步在终态回收前记录 Context 位置，回收后核对执行器弱引用失效。观察 Request 本身不延长模型 Context 生命周期，Runner 继续缓存 batch 1/2 工作区。该验收不修改 Factory、生产停止配置或协议实现。

异步 HTTP 停止验收另外创建专用 Runtime，按测试停止词元重建每个图片的 CPU 参考；执行层补位仍保留原生完整参考。响应和 Context 位置分别按每个参考长度核对，累计生成数取各请求长度之和。回收观察增加原子释放序号，核对短请求先于长请求销毁；它只记录执行器回收顺序，不持有其他 Context，也不推断客户端线程返回顺序。默认 CPU 的 `embedding_request_service_test` 增加双客户端、3/8 输出及 Completion/SSE 互换测试，GPU 场景再检查批次收缩和模型调用计数。

HTTP 补位验收把暂停点放在 `ExecutorBatchRunner` 包装器，而非替换模型 Context：底层仍看到真实 `EmbeddingRequestExecutor` 和 CUDA Context。包装器转发 Prefill/Decode 与请求释放，只在短请求回收、长请求前进一步后等待新 HTTP 请求进入提交缓冲；恢复后记录长请求与补位请求共同 Decode 的次数。主线程仅在这个明确暂停点读取长请求位置，恢复前释放临时观察引用，避免验收自身延长 Context 生命周期。

`CudaEmbeddingBatchRunner` 的三参数构造函数可显式指定量化 GEMV 路径，并在创建 Packed Prefill 与 Decode 工作区时传入相同配置。请求级 Context 仍由调用者配置，因为串行 Prefill 和 Runtime 单请求执行直接使用该 Context。SmolVLM 检查器用一个语言路径参数同时配置两者，避免只切换单请求或批量执行的一半。原有两参数构造函数保留 `Adaptive` 默认行为。

Engine 已支持通过 `TokenizerBackend` 注入 tokenizer。默认路径使用 toy tokenizer；启用 llama.cpp 后，可验证真实 TinyLlama tokenizer 已进入 Engine 的 prompt、Request 和 Runtime 链路：

```bash
cmake -S code/engine -B /tmp/cpp-llm-engine-real-tokenizer \
  -DCHAPTER01_ENABLE_LLAMA_CPP=ON \
  -DLLAMA_CPP_ROOT="$PWD/llama.cpp"
cmake --build /tmp/cpp-llm-engine-real-tokenizer --target real_tokenizer_engine_smoke
/tmp/cpp-llm-engine-real-tokenizer/real_tokenizer_engine_smoke \
  llama.cpp/models/tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf
```

这个 smoke 只验证 tokenizer contract。继续构建真实生成目标，可验证同一套 Chapter06 Runtime 驱动真实模型：

```bash
cmake -S code/engine -B /tmp/cpp-llm-engine-real-generation \
  -DCHAPTER01_ENABLE_LLAMA_CPP=ON \
  -DLLAMA_CPP_ROOT="$PWD/llama.cpp" \
  -DCHAPTER05_SOURCE_DIR="$PWD/code/chapter05_quantization" \
  -DCPP_LLM_ENGINE_REAL_MODEL="$PWD/llama.cpp/models/tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf" \
  -DCMAKE_BUILD_TYPE=Release
cmake --build /tmp/cpp-llm-engine-real-generation \
  --target real_tinyllama_generation_smoke real_tinyllama_batch_smoke \
  real_tinyllama_serving_smoke \
  real_tinyllama_http_adapter_smoke -j2
/tmp/cpp-llm-engine-real-generation/real_tinyllama_generation_smoke \
  llama.cpp/models/tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf \
  4 "Hello TinyLlama"
ctest --test-dir /tmp/cpp-llm-engine-real-generation \
  -R 'real_tinyllama_(generation|batch|serving|http_adapter)_test' --output-on-failure
```

设置 `CPP_LLM_ENGINE_REAL_MODEL` 后才会注册标记为 `real_model;slow` 的真实模型 CTest，默认无模型构建仍只运行轻量测试。当前基线输出 6 个 prompt token，并生成 `29892 306 29915 29885`，解码文本为 `, I'm`。CTest 在同一 Engine 上连续生成两次，断言 `golden_tokens_match: true` 和 `context_isolation_match: true`。

`RealLlamaExecutorFactory` 长期持有只读 CPU Model，每次 `create_executor()` 创建一个独立 Context。Model 从 GGUF 自动识别 `llama` 或 `qwen3`；Context 独占 position 和每层连续或分页 K/V。`decode_batch()` 校验 position 后，在每层合并多个 Context 的 Q/K/V、输出投影、FFN 和 LM Head Linear；scalar Q4_K/Q6_K/Q8_0 backend 一次遍历权重并累加多个输入行。真实 batch 测试证明不同长度 prompt 的 logits 和固定输出与顺序执行一致，错误 position 或 token 不会提交状态。AVX2 batch 仍使用逐行兼容路径，因此尚不宣称批量吞吐收益。

Qwen1.5-MoE 使用独立的 `RealQwen2MoeExecutorFactory`，共享模型索引和全局权重，为每个请求创建 24 层 K/V Context。Factory 同时实现 `ExecutorBatchRunner`：校验请求 ID、Context 和位置后，按层合并多个请求的 MoE 分发，任一层失败时恢复整批 Context。`real_qwen15_moe_scheduling_smoke` 已验证 Chapter08 用一次 batch runner 调用推进两个请求。Factory 的类型化 `RealQwen2MoeBatchMode` 可在同一二进制中选择逐行基线或按专家分组执行，默认使用分组路径；EXP-CPU-13～18 已依次覆盖 MoE 子层、完整 Decode、batch 与多步范围、Chapter08 固定队列和 Chapter10 动态准入，并保持数值、词元与生命周期闸门。Factory 还可设置 LRU 层权重缓存容量并读取命中、未命中和常驻字节；默认关闭，避免 7.4 GB GGUF 的专家层长期占用 CPU 内存。

DeepSeek-V2-Lite 使用 `RealDeepSeek2ExecutorFactory` 进入同一个 Chapter06 Runtime。Factory 共享 GGUF 索引、embedding、最终归一化和 LM Head；每个执行器持有独立的 27 层压缩 MLA Context。Prefill 按层加载权重并处理该层的全部 prompt 词元，Decode 继续同一分层历史。Factory 可配置有界层权重缓存并读取命中与常驻字节，默认关闭以控制内存。`run_deepseek_v2_lite_generation.sh` 已固定 `Hello` 生成 `11 304`、文本 `, I`，并检查默认两轮模型执行产生 54 次层读取且没有常驻副本。Factory 还实现 Chapter08 `ExecutorBatchRunner`：每层先按请求推进独立 MLA，再把同层 FFN 输入按专家分组执行；失败时恢复整批 Context。真实双请求调度固定生成 `185 85770`。Factory 的类型化模式可选择逐请求基线或专家分组；EXP-CPU-19 在 batch 2、单步 Decode 下记录到 `0.943` 的中位数比例。Chapter10 已验证四请求动态准入、两次双请求组批与终态释放，并通过通用 `HttpAdapter` 核对同步 Completion、SSE 和指标。HTTP Adapter 当前顺序执行请求；融合 Tensor kernel 和并发 socket 服务仍是独立扩展。

`RealDeepSeek2CudaExecutorFactory` 复用同一个 Chapter06 执行器接口：Factory 共享 27 层设备权重，每个 Executor 独占请求 Context。默认 Context 使用连续压缩 MLA，此时 `bind_request()` 不分配外部资源；调用 `configure_paged_mla_cache()` 后，Factory 才共享 Chapter07 块池和 `CudaPagedMlaCache`，并在准入时把请求 ID、页表与 Context 绑定。Prefill 把一个 chunk 打包为 `[T,D]` hidden，复用同一组 Dense/Attention 与 MoE 工作区穿过 27 层；embedding lookup 仍逐行完成，再进入 Tensor 路径。连续或分页缓存都只在完整 chunk 成功后提交位置，失败时裁剪到调用前状态。Factory 同时实现 Chapter08 `ExecutorBatchRunner`：各请求先读取自己的 MLA 历史，再按专家打包 FFN 输入；Gate、Up、Down 与共享专家执行真实批量量化 Linear，精确批量大小的工作区由 Factory 持久复用。Factory 默认使用 `AbsorbedThreeStage` MLA、`DeviceRouterPackedDispatch` MoE Prefill 和 `AdaptiveAllWarp` GEMV；类型化选择会传入请求 Context 与 batch workspace，benchmark 可显式创建旧路径或 `DeviceGroupedDispatch` 候选。EXP-GPU-24、26、29 依次验证 IQ4_NL、Q2_K 与 Q3_K 单 Warp；EXP-GPU-31 再把每层 Router 与 Top-K 放到设备执行，只回传 `[T,K]` 路由结果。长度 32/128 的完整 Prefill 分别改善约 `4.3%/5.9%`，最大 logits 误差不超过 `3.91e-5`。EXP-GPU-32 确认完整 hidden D2H 已消失。EXP-GPU-33 虽然把专家行号和权重表留在设备端，但长度 32 回退约 `22.5%`、长度 128 基本持平，因此没有替换默认 Host 分组。连续与分页 27 层、真实 Runtime、Serving、双请求批提交和终态零占用均已通过。

`real_deepseek2_cuda_http_server` 是应用组合根：它加载 llama.cpp Tokenizer 与 CUDA Factory，把文本分词回调注入 `HttpAdapter`，再把分页 MLA 资源和 batch runner 注入 `ServiceCore`。Transport、Adapter 和 ServiceCore 不包含模型词表或 CUDA 类型。回环脚本使用文本 `prompt` 验证 Completion、SSE 和终态释放；当前 cpp-httplib 入口仍串行调用 Adapter，因此该入口证明协议组合成立，不作为并发 HTTP 组批证据。

启用分页 K/V 后，CPU 和 CUDA Factory 都持有 `RadixPrefixCache`。请求结束时，完整物理块在释放请求页表前发布到前缀索引；新请求准入只估算可复用长度，获得运行槽时才重新查询并同步共享 `BlockTable`、Request 的 Prefill 进度和 CPU/CUDA Context 位置。`PrefixBlockStore` 让索引共用匹配和淘汰算法，同时保留两种 payload 的清理时序。容量不足时，数据面先回收最久未使用的索引独占叶端块，再重试预留；真实 CPU 和 CUDA 测试都使用相同四词元前缀比较冷启动与缓存命中路径，验证 logits 或首个生成词元一致。

真实服务 smoke 根据 Factory 报告的架构选择 TinyLlama 或 Qwen3 固定 prompt 与 golden，并为两个请求创建独立 Executor。长 prompt 分块追加到同一 Context，中间 chunk 不产生 logits；测试还会先发布一组真实 K/V 前缀，再让冷请求与命中请求依次入队，检查后者先执行。terminal release 后 Executor/Context 和请求 block table 被释放，Radix 索引可继续持有可复用物理块。HTTP 组合测试用同一配置验证同步 Completion、SSE 和 metrics；`real_serving_match: true` 是 ServiceCore 闭环的总通过标记。

`real_tinyllama_http_adapter_smoke` 把同一 Factory 注入 Chapter10 `HttpAdapter`，验证同步 JSON 返回第一组 token、SSE 按顺序返回第二组 token，并核对两个请求的 accepted/completed/released/generated metrics。需要继续验证真实 socket 时运行 `bash code/engine/scripts/run_real_http_server.sh --check`；去掉 `--check` 会保留服务供手工 curl。transport 只处理 HTTP/SSE，并用互斥锁串行调用当前单线程 ServiceCore。

真实服务性能基线使用独立脚本，默认执行一次 warmup 和三轮测量：

```bash
bash code/engine/scripts/run_real_serving_benchmark.sh
```

结果写入 `code/chapter09_performance/results/tinyllama_service_cpu_baseline.json`。`memory_bytes` 分别保存共享模型的 Tensor payload、两个 Context 在释放前实际提交的连续 K/V 和进程峰值 RSS；三者不是可直接相加的互斥分类。比较前必须保持 CPU、编译器、Release 构建、模型、prompt 和 token budget 一致；正确性字段失败时，不使用延迟、吞吐或内存数字做优化结论。

真实 scalar Linear batch 使用另一个配对实验：

```bash
bash code/engine/scripts/run_real_batch_benchmark.sh
```

该实验排除模型加载和 prefill，只比较两个真实 Context 的顺序 decode 与 batch decode。当前归档结果的 batch 均值比顺序路径更慢，因此该实现保留为正确性台阶，不作为默认性能路径。

需要继续定位真实 CPU Decoder 内部耗时时，运行：

```bash
bash code/engine/scripts/run_real_decoder_profile.sh
```

该脚本只在专用 Context 上开启 profiling，默认生成路径不读取时钟。结果写入 Chapter09 的历史性能资产目录；只有 golden token、Decoder 顶层计时和 FFN 子项闭合全部通过，脚本才接受并归档结果。

profile CLI 的第三个参数可以选择 `scalar`、`q4-avx2`、`q6-avx2`、`q4-attention-avx2` 或 `optimized-avx2`。前三个实验模式分别只切换 FFN gate/up、FFN down 或 Attention QKV/out，组合模式同时启用三个已验证作用域并保持 LM Head scalar；历史 A/B 脚本归档在 `code/chapter09_performance/legacy/chapter08_profiling/scripts/`。

AVX2 路径会在选择时检查 AVX2 与 FMA，不能运行时直接返回错误，不静默回退。
