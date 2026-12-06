// 多模态服务验收：完整 Prompt 的 CPU Decoder 参考与释放观察。
// 职责：独立于 HTTP 解析构造参考序列，记录真实执行器销毁前的位置。
// 契约：观察记录不持有 Context；视觉输入复用已验证的视觉嵌入。
// 验证：cuda_smolvlm_context_inspect 的 service-alternate-question 模式。
#pragma once

#include "cpp_llm_engine/embedding_request_executor.h"
#include "cpp_llm_engine/model/real_llama_cpu_decoder.h"
#include "chapter06_generation/runtime.h"
#include "chapter06_generation/sampler.h"
#include "multimodal/input_embedding.h"
#include "multimodal/smolvlm_prompt.h"
#include "real_tokenizer.h"
#include <atomic>
#include <cmath>
#include <limits>
#include <memory>
#include <string>
#include <utility>
#include <vector>

struct SmolvlmHttpReference {
    chapter06_generation::TokenSequence tokens;
    std::size_t positions = 0;
};

inline bool smolvlm_visual_matches(const float* actual, const float* expected, std::size_t count) {
    for (std::size_t index = 0; index < count; ++index) {
        const float difference = std::fabs(actual[index] - expected[index]);
        if (!std::isfinite(difference) || difference > 1.0e-3F) return false;
    }
    return true;
}

inline bool smolvlm_http_sse_matches(
    const std::string& body, const chapter06_generation::TokenSequence& tokens) {
    std::size_t cursor = 0;
    for (std::size_t index = 0; index < tokens.size(); ++index) {
        const auto event = "data: {\"token\":" + std::to_string(tokens[index]) +
            ",\"step\":" + std::to_string(index) + "}";
        const auto found = body.find(event, cursor);
        if (found == std::string::npos) return false;
        cursor = found + event.size();
    }
    std::size_t count = 0;
    cursor = 0;
    while ((cursor = body.find("data: {\"token\":", cursor)) != std::string::npos) { ++count; ++cursor; }
    return count == tokens.size();
}

inline bool make_smolvlm_http_reference(
    const chapter01::RealLlamaCpuModel& model, const chapter01::RealTokenizer& tokenizer,
    const std::string& question, const std::vector<float>& visual,
    std::size_t visual_rows, std::size_t width,
    chapter06_generation::GenerationConfig config,
    SmolvlmHttpReference* output, std::string* error) {
    multimodal::SmolvlmPromptChunks prompt;
    if (!multimodal::build_smolvlm_single_turn_prompt(question, 0, 0, &prompt, error)) return false;
    chapter01::TokenSequence tokens;
    std::size_t placeholder = std::numeric_limits<std::size_t>::max();
    for (const auto& chunk : prompt.chunks) {
        if (chunk.kind == multimodal::PromptChunkKind::Text) {
            const auto part = tokenizer.encode(chunk.text, false, true);
            tokens.insert(tokens.end(), part.begin(), part.end());
        } else {
            if (placeholder != std::numeric_limits<std::size_t>::max()) return false;
            placeholder = tokens.size();
            tokens.push_back(0);
        }
    }
    if (placeholder == std::numeric_limits<std::size_t>::max()) return false;
    cpp_llm_engine::core::DecoderEmbeddingSequence text;
    if (!model.embed_tokens(tokens, &text, error)) return false;
    multimodal::MultimodalEmbeddingSequence sequence;
    if (!multimodal::compose_multimodal_embeddings(
            {text.token_count, text.hidden_size, std::move(text.values)},
            {{placeholder, {visual_rows, width, visual}}}, &sequence, error)) return false;
    output->positions = sequence.embeddings.rows;
    config.max_context_tokens = output->positions + config.max_new_tokens;
    auto executor = cpp_llm_engine::EmbeddingRequestExecutor::create(model.create_context(),
        {sequence.embeddings.rows, sequence.embeddings.cols, std::move(sequence.embeddings.values)}, error);
    if (!executor) return false;
    chapter06_generation::Runtime runtime(config);
    chapter06_generation::GreedySampler sampler;
    chapter06_generation::Request request(chapter06_generation::TokenSequence(output->positions, 0));
    runtime.generate(request, sampler, *executor);
    output->tokens = request.generated();
    if (!request.finished() && error) *error = request.failure_reason();
    return request.finished();
}

struct SmolvlmHttpReleaseSequence {
    std::atomic<std::size_t> next{0};
};

struct SmolvlmHttpObservation {
    std::size_t variant = 0;
    std::size_t positions = 0;
    std::size_t capacity = 0;
    std::atomic<std::size_t> final_position{0};
    std::atomic<bool> released{false};
    std::shared_ptr<SmolvlmHttpReleaseSequence> release_sequence;
    std::atomic<std::size_t> release_order{0};
};

struct SmolvlmHttpExecutorOwner {
    std::shared_ptr<cpp_llm_engine::EmbeddingRequestExecutor> executor;
    std::shared_ptr<SmolvlmHttpObservation> observation;
    ~SmolvlmHttpExecutorOwner() {
        observation->final_position = executor->context_token_count();
        if (observation->release_sequence) {
            observation->release_order = observation->release_sequence->next.fetch_add(1) + 1;
        }
        observation->released = true;
    }
};

inline std::shared_ptr<chapter06_generation::RequestModelExecutor> observe_smolvlm_http_executor(
    std::shared_ptr<cpp_llm_engine::EmbeddingRequestExecutor> executor,
    std::shared_ptr<SmolvlmHttpObservation> observation) {
    auto owner = std::make_shared<SmolvlmHttpExecutorOwner>();
    owner->executor = std::move(executor);
    owner->observation = std::move(observation);
    return {owner, owner->executor.get()};
}
