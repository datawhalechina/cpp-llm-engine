// 多模态 HTTP 验收：在真实批执行器外控制补位交接顺序。
// 职责：短请求释放后允许一次单请求 Decode，再等待 HTTP 提交缓冲。
// 边界：只用于验收，不修改模型 logits、Runtime 或生产调度策略。
// 验证：cuda_smolvlm_context_inspect 的 http-refill 模式。
#pragma once

#include "cpp_llm_engine/cuda_embedding_batch_runner.h"
#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <mutex>

class CudaHttpRefillGate final : public chapter06_generation::ExecutorBatchRunner {
public:
    explicit CudaHttpRefillGate(const cpp_llm_engine::CudaEmbeddingBatchRunner& runner) : runner_(runner) {}

    void arm(std::size_t short_id, std::size_t long_id, std::size_t refill_id) {
        const std::lock_guard<std::mutex> lock(mutex_);
        short_id_ = short_id; long_id_ = long_id; refill_id_ = refill_id;
        short_released_ = false; progressed_ = false; paused_ = false; opened_ = false;
        refill_pairs_ = 0;
        armed_ = true;
    }

    bool wait_paused() const {
        std::unique_lock<std::mutex> lock(mutex_);
        return changed_.wait_for(lock, std::chrono::seconds(30), [&] { return paused_; });
    }

    void open() const {
        { const std::lock_guard<std::mutex> lock(mutex_); opened_ = true; }
        changed_.notify_all();
    }

    std::size_t refill_pairs() const {
        const std::lock_guard<std::mutex> lock(mutex_);
        return refill_pairs_;
    }

    bool supports_prefill_batch() const override { return runner_.supports_prefill_batch(); }

    bool bind_request(const std::shared_ptr<chapter06_generation::RequestModelExecutor>& executor,
                      std::size_t id, std::string* error) const override {
        return runner_.bind_request(executor, id, error);
    }

    void release_request(std::size_t id) const override {
        runner_.release_request(id);
        const std::lock_guard<std::mutex> lock(mutex_);
        if (armed_ && id == short_id_) short_released_ = true;
    }

    bool prefill_batch(const std::vector<std::shared_ptr<chapter06_generation::RequestModelExecutor>>& executors,
                       const std::vector<chapter06_generation::TokenSequence>& prompts,
                       const std::vector<std::size_t>& ids,
                       std::vector<chapter06_generation::Logits>* logits,
                       std::string* error) const override {
        return runner_.prefill_batch(executors, prompts, ids, logits, error);
    }

    bool decode_batch(const std::vector<std::shared_ptr<chapter06_generation::RequestModelExecutor>>& executors,
                      const chapter06_generation::TokenSequence& tokens,
                      const std::vector<std::size_t>& positions,
                      const std::vector<std::size_t>& ids,
                      std::vector<chapter06_generation::Logits>* logits,
                      std::string* error) const override {
        {
            std::unique_lock<std::mutex> lock(mutex_);
            if (armed_ && short_released_ && ids.size() == 1 && ids[0] == long_id_ && !opened_) {
                if (!progressed_) {
                    progressed_ = true;
                } else {
                    paused_ = true;
                    changed_.notify_all();
                    if (!changed_.wait_for(lock, std::chrono::seconds(30), [&] { return opened_; })) {
                        if (error) *error = "HTTP refill gate timed out waiting for a queued submission";
                        return false;
                    }
                }
            }
        }
        const bool ok = runner_.decode_batch(executors, tokens, positions, ids, logits, error);
        if (ok) {
            const std::lock_guard<std::mutex> lock(mutex_);
            if (armed_ && ids.size() == 2 &&
                std::find(ids.begin(), ids.end(), long_id_) != ids.end() &&
                std::find(ids.begin(), ids.end(), refill_id_) != ids.end()) ++refill_pairs_;
        }
        return ok;
    }

private:
    const cpp_llm_engine::CudaEmbeddingBatchRunner& runner_;
    mutable std::mutex mutex_;
    mutable std::condition_variable changed_;
    std::size_t short_id_ = 0, long_id_ = 0, refill_id_ = 0;
    bool armed_ = false;
    mutable bool short_released_ = false, progressed_ = false, paused_ = false, opened_ = false;
    mutable std::size_t refill_pairs_ = 0;
};
