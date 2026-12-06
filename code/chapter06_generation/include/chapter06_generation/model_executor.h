// Chapter 06：声明单请求模型执行器契约。
// 职责：为一个 Request 持有模型侧状态，并向 Runtime 提供 prefill/decode logits。
// 生命周期：ServiceCore 或调用方持有 executor，terminal cleanup 时与请求一起释放。
#pragma once

#include "chapter06_generation/generation_types.h"

#include <memory>
#include <string>
#include <vector>

namespace chapter06_generation {

struct ModelExecutionState {
    bool available = false;
    std::size_t committed_tokens = 0;
    std::size_t kv_layer_count = 0;
    bool stores_kv_values = false;
};

class RequestModelExecutor {
public:
    virtual ~RequestModelExecutor() = default;

    virtual RequestModelExecutor* underlying_executor() { return this; }

    virtual bool prefill(const TokenSequence& prompt,
                         Logits* logits,
                         std::string* error) = 0;
    virtual bool supports_chunked_prefill() const { return false; }
    virtual bool prefill_chunk(const TokenSequence& prompt,
                               bool start_new_sequence,
                               bool produce_logits,
                               Logits* logits,
                               std::string* error) {
        if (!start_new_sequence || !produce_logits) {
            if (error != nullptr) {
                *error = "model executor does not support chunked prefill";
            }
            return false;
        }
        return prefill(prompt, logits, error);
    }
    virtual bool decode(TokenId token,
                        Logits* logits,
                        std::string* error) = 0;
    virtual ModelExecutionState execution_state() const { return {}; }
};

class ExecutorBatchRunner {
public:
    virtual ~ExecutorBatchRunner() = default;

    virtual bool bind_request(
        const std::shared_ptr<RequestModelExecutor>&,
        std::size_t,
        std::string* error = nullptr) const {
        if (error != nullptr) error->clear();
        return true;
    }
    virtual void release_request(std::size_t) const {}
    virtual std::size_t estimate_cached_prefix(const Request&) const {
        return 0;
    }
    virtual bool adopt_cached_prefix(
        const std::shared_ptr<RequestModelExecutor>&,
        std::size_t,
        Request&,
        std::string* error = nullptr) const {
        if (error != nullptr) error->clear();
        return true;
    }
    virtual void publish_cached_prefix(std::size_t, const Request&) const {}

    virtual bool supports_prefill_batch() const { return false; }
    // 成功时全部执行器完成完整 Prefill；失败时实现必须恢复所有模型 Context。
    virtual bool prefill_batch(
        const std::vector<std::shared_ptr<RequestModelExecutor>>&,
        const std::vector<TokenSequence>&,
        const std::vector<std::size_t>&,
        std::vector<Logits>*,
        std::string* error = nullptr) const {
        if (error != nullptr) *error = "executor does not support batched prefill";
        return false;
    }

    // 成功时每个执行器恰好推进一个位置，并返回同顺序 logits。
    // 返回 false 时实现负责恢复模型 Context。抛异常或成功后的采样/提交失败
    // 会终止整组请求；调用方释放 Context，Scheduler 只清理外部 K/V 和暂存结果。
    virtual bool decode_batch(
        const std::vector<std::shared_ptr<RequestModelExecutor>>& executors,
        const TokenSequence& tokens,
        const std::vector<std::size_t>& expected_positions,
        const std::vector<std::size_t>& request_ids,
        std::vector<Logits>* logits,
        std::string* error = nullptr) const = 0;
};

}  // namespace chapter06_generation
