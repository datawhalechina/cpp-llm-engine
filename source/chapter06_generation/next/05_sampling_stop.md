# 06.5 采样下一个词元并判断停止

模型输出的是每个候选词元的 logits，生成循环需要把它们变成一个词元 ID。采样器（`Sampler`）只负责选择，Runtime 在提交词元后判断 EOS 和长度上限；分开这两个动作可以独立验证数值决策与生命周期。

Greedy 与 Temperature Softmax 的统一定义和数值边界见 [`F-SAMPLE-01`](../../reference/formulas.md#f-sample-01)。

## Greedy 采样基线

当前默认实现是 Greedy Sampler，代码位于 <a href="https://github.com/datawhalechina/cpp-llm-engine/blob/main/code/chapter06_generation/src/sampler.cpp"><code>sampler.cpp</code></a>。它返回最大 logit 所在的索引：

```text
logits = [0.1, 0.9, 0.2]
token  = argmax(logits) = 1
```

Greedy 不需要随机数，同一组 logits 始终产生同一个词元，适合作为 Runtime、KV Cache 和批处理重构时的正确性基线。

空 logits 没有可选择的词元。`GreedySampler` 会抛出 `std::invalid_argument`；Runtime 在调用采样器前先把模型返回的空 logits 转换为请求 `Failed`，因此不会把合法词元 `0` 当作错误占位值。

| 对象 | 决定什么 | 不决定什么 |
| --- | --- | --- |
| 模型执行器 | 返回候选 logits | 不选择词元，不结束请求 |
| `Sampler` | 从 logits 选择词元 ID | 不修改请求状态 |
| `Runtime` | 提交词元并判断停止 | 不改变模型内部 logits 算法 |

本章公共实现使用贪心采样固定生成结果。Temperature、top-k 和 top-p 可以作为采样器扩展：它们增加配置与统计测试，同时沿用相同的预填充和逐词元解码顺序。

## 两个停止条件

Runtime 每次提交采样结果后检查：

1. 词元是否等于 `eos_token_id`；
2. 已生成数量是否达到 `max_new_tokens`。

`max_context_tokens` 在模型执行前做准入检查。如果 prompt 长度加计划输出长度超过上限，请求直接进入 `Rejected`，而不是生成到一半再越界。

| 条件 | 检查时机 | 请求结果 |
| --- | --- | --- |
| EOS | 当前词元提交后 | `Finished`，保留 EOS 词元 |
| 输出长度上限 | 当前词元提交后 | `Finished` |
| 上下文预算不足 | Prefill 前 | `Rejected`，不产生输出 |
| 空 logits 或模型错误 | 采样前 | `Failed`，不产生占位词元 |

EOS 词元本身会提交给请求并交给流式输出，但不需要再把它送进一次 Decode。若输入长度为 `P`，实际生成 `G` 个词元（包含 EOS），首个词元来自 Prefill，后面只执行 `G-1` 次 Decode，模型 Context 最终位置为 `P+G-1`。因此首个词元就是 EOS 时，输出长度为 1，Decode 次数为 0，Context 仍停在 `P`。

验证提前停止时，应把长度上限设得更大，例如上限为 8，却固定在第 1、2、5 个词元输出 EOS。若上限与 EOS 位置恰好相同，测试通过也无法区分是 EOS 还是长度上限起作用。Engine 的 `embedding_request_service_test` 用合成 Context 覆盖这些位置，并核对同步响应、SSE、异步服务计数和资源释放；真实模型对照仍用于验证实际计算结果。

CPU 默认测试还用两个客户端线程提交不同停止长度的请求，让短请求在第 3 个词元遇到测试 EOS，长请求一直生成到上限 8，并轮流使用普通响应和 SSE。它核对各自序列、事件步号、最终位置和释放计数，便于先在无 GPU 环境理解同一个异步服务怎样处理不同输出长度；是否实际进入张量批处理，由 CUDA 的模型调用与请求步数另行验证。

真实模型也可以验证停止逻辑：保持模型 logits 和贪心采样原样，从固定参考中选择一个较早出现的普通词元，将它配置为本次测试的停止词元。一个请求遇到它后正常完成，另一个请求继续到生成上限；这样能够比较不同输出长度下的位置和释放。这里改变的是测试 Runtime 的停止配置，不是模型词表中自然 EOS 的含义。SmolVLM 的可选生命周期验收同时检查批次收缩和补位，入口见[多模态代码说明](https://github.com/datawhalechina/cpp-llm-engine/blob/main/code/multimodal/README.md)。取消则由服务主动终止，进入独立终态并单独计数。

## 验证选择和停止

```bash
cmake -S code/chapter06_generation -B /tmp/cpp-llm-chapter06-sampling \
  -DCMAKE_BUILD_TYPE=Release
cmake --build /tmp/cpp-llm-chapter06-sampling \
  --target chapter06_sampler_test chapter06_generation_test -j2
ctest --test-dir /tmp/cpp-llm-chapter06-sampling \
  -R 'chapter06_(sampler|generation)_test' --output-on-failure
```

Sampler 测试固定 `[0.1, 0.9, 0.2] -> 1` 并检查空输入抛出异常；Generation 测试把 token `7` 配置为 EOS，确认只生成一个词元就进入 `Finished`。下一篇区分停止判断所见的词元历史与模型真正保存的 K/V。
