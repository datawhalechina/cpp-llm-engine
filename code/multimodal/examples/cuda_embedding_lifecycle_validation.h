// 多模态 CUDA 生命周期验收：指定停止词元、批次收缩与请求补位。
// 职责：用真实图文嵌入和贪心结果检查正常完成、取消及资源复用。
// 边界：停止词元由固定参考选择，不宣称触发了模型自然 EOS。
// 验证：cuda_smolvlm_context_inspect 的 lifecycle-rounds 可选入口。
#pragma once

#include "cpp_llm_engine/cuda_embedding_batch_runner.h"
#include "cpp_llm_engine/embedding_request_executor.h"
#include "cpp_llm_engine/model/real_llama_cpu_decoder.h"
#include "cpp_llm_engine/model/real_llama_cuda_model.h"
#include "chapter10_serving/service_core.h"
#include "chapter06_generation/runtime.h"
#include <algorithm>
#include <functional>
#include <iostream>
#include <memory>
#include <string>
#include <vector>

inline bool validate_cuda_embedding_lifecycle(
    const chapter01::RealLlamaCpuModel& cpu_model,
    const cpp_llm_engine::model::RealLlamaCudaModel& cuda_model,
    const std::vector<cpp_llm_engine::core::DecoderEmbeddingSequence>& inputs,
    const std::vector<chapter06_generation::TokenSequence>& full_reference,
    const std::function<std::unique_ptr<cpp_llm_engine::model::RealLlamaCudaContext>(
        std::size_t, std::string*)>& create_context,
    cpp_llm_engine::cuda::CudaQuantizedGemvPath path,
    std::size_t generation_limit, std::size_t rounds) {
    using cpp_llm_engine::EmbeddingRequestExecutor;
    using chapter06_generation::Request;
    using chapter06_generation::TokenSequence;
    std::string error;
    const auto fail = [&](const std::string& reason) {
        std::cerr << "CUDA lifecycle validation failed: " << reason << " detail=" << error << '\n';
        return false;
    };
    if (inputs.size() != 2 || full_reference.size() != 2 || rounds < 2 || generation_limit < 8 ||
        full_reference[0].size() != generation_limit || full_reference[1].size() != generation_limit) {
        return fail("two full reference sequences and at least two rounds are required");
    }
    // 只选前四个输出中首次出现、且不在长请求序列中的词元，留下继续与补位窗口。
    std::size_t stop_index = generation_limit;
    for (std::size_t index = 2; index < std::min<std::size_t>(4, generation_limit - 3); ++index) {
        const auto token = full_reference[0][index];
        if (std::find(full_reference[0].begin(), full_reference[0].begin() + index, token) ==
                full_reference[0].begin() + index &&
            std::find(full_reference[1].begin(), full_reference[1].end(), token) == full_reference[1].end()) {
            stop_index = index;
            break;
        }
    }
    if (stop_index == generation_limit) return fail("references do not provide a distinguishing early stop token");
    chapter06_generation::GenerationConfig config;
    config.max_new_tokens = generation_limit;
    config.max_context_tokens = std::max(inputs[0].token_count, inputs[1].token_count) + generation_limit;
    config.eos_token_id = full_reference[0][stop_index];
    chapter06_generation::Runtime runtime(config);
    chapter06_generation::GreedySampler sampler;
    std::vector<TokenSequence> expected(2);
    for (std::size_t index = 0; index < inputs.size(); ++index) {
        auto executor = EmbeddingRequestExecutor::create(cpu_model.create_context(), inputs[index], &error);
        if (!executor) return fail("CPU executor creation");
        Request request(TokenSequence(inputs[index].token_count, 0));
        runtime.generate(request, sampler, *executor);
        expected[index] = request.generated();
        const TokenSequence reference(full_reference[index].begin(), full_reference[index].begin() +
            (index == 0 ? stop_index + 1 : generation_limit));
        if (!request.finished() || expected[index] != reference) return fail("CPU stopping reference");
    }
    cpp_llm_engine::CudaEmbeddingBatchRunner runner(cuda_model,
        cpp_llm_engine::CudaEmbeddingPrefillPath::PackedEqualLength, path);
    chapter10_serving::ServiceCore service(2, 2, {}, {}, {}, &runner);
    std::size_t warm_bytes = 0, warm_tables = 0, total_generated = 0, total_completed = 0, total_cancelled = 0;
    std::cout << "lifecycle_stop_policy: test-configured-token token=" << config.eos_token_id
              << " short_tokens=" << expected[0].size() << " long_tokens=" << expected[1].size()
              << " model_eos=" << cuda_model.eos_token_id() << std::endl;
    for (std::size_t round = 1; round <= rounds; ++round) {
        const bool cancel_refill = round % 2 == 0;
        std::vector<std::unique_ptr<Request>> requests;
        std::vector<std::weak_ptr<EmbeddingRequestExecutor>> executors(3);
        std::vector<std::size_t> positions(3, 0);
        for (std::size_t index = 0; index < 3; ++index) {
            requests.push_back(std::make_unique<Request>(TokenSequence(inputs[index == 1 ? 1 : 0].token_count, 0)));
        }
        const auto admit = [&](std::size_t index) {
            const auto& input = inputs[index == 1 ? 1 : 0];
            auto context = create_context(input.token_count + generation_limit, &error);
            if (!context || context->capacity_tokens() != input.token_count + generation_limit) return false;
            auto executor = EmbeddingRequestExecutor::create(std::move(context), input, &error);
            if (!executor) return false;
            executors[index] = executor;
            return service.admit(round * 10 + index, *requests[index], sampler, executor).accepted();
        };
        std::size_t paired_decode_steps = 0;
        const auto step = [&]() {
            const auto stats = service.dispatch_step(runtime, 2048);
            paired_decode_steps += stats.tensor_batch_requests == 2 ? 1 : 0;
            for (std::size_t index = 0; index < 3; ++index) {
                if (const auto executor = executors[index].lock()) positions[index] = executor->context_token_count();
                if (requests[index]->failed()) error = requests[index]->failure_reason();
            }
            return stats.scheduled_requests > 0 && error.empty();
        };
        if (!admit(0) || !admit(1)) return fail("initial admission");
        for (std::size_t count = 0; count < generation_limit && !requests[0]->terminal(); ++count) {
            if (!step()) return fail("initial paired execution");
        }
        if (!requests[0]->finished() || requests[0]->generated() != expected[0] ||
            requests[1]->terminal() || paired_decode_steps == 0 || service.release_terminal() != 1 ||
            !executors[0].expired()) return fail("early completion and release");
        const auto before_single = requests[1]->generated_size();
        if (!step() || requests[1]->terminal() || requests[1]->generated_size() != before_single + 1 ||
            requests[0]->generated() != expected[0] || !executors[0].expired()) return fail("batch 2 to 1 continuation");
        const auto before_refill_pairs = paired_decode_steps;
        if (!admit(2)) return fail("refill admission");
        for (std::size_t count = 0; count < 2 * generation_limit + 4 && service.inflight_size() != 0; ++count) {
            if (!step()) return fail("refilled execution");
            if (cancel_refill && requests[2]->generated_size() >= 2 && !requests[2]->terminal()) {
                if (!service.cancel(round * 10 + 2)) return fail("refill cancellation");
            }
            service.release_terminal();
        }
        const auto refill_count = cancel_refill ? 2U : expected[0].size();
        if (service.inflight_size() != 0 || paired_decode_steps == before_refill_pairs) return fail("refilled paired decode");
        for (std::size_t index = 0; index < 3; ++index) {
            const auto source_index = index == 1 ? 1U : 0U;
            const auto count = index == 2 ? refill_count : expected[source_index].size();
            const TokenSequence reference(expected[source_index].begin(), expected[source_index].begin() + count);
            if (!executors[index].expired() || requests[index]->generated() != reference ||
                positions[index] != inputs[source_index].token_count + count - 1 ||
                (index == 2 && cancel_refill ? !requests[index]->cancelled() : !requests[index]->finished())) {
                return fail("final tokens, position, terminal state or release");
            }
        }
        total_generated += expected[0].size() + expected[1].size() + refill_count;
        total_completed += cancel_refill ? 2 : 3;
        total_cancelled += cancel_refill ? 1 : 0;
        const auto metrics = service.metrics();
        if (metrics.accepted_total != 3 * round || metrics.released_total != 3 * round ||
            metrics.completed_total != total_completed || metrics.cancelled_total != total_cancelled ||
            metrics.generated_tokens_total != total_generated || metrics.failed_total != 0 || metrics.timed_out_total != 0 ||
            runner.workspace_count() != 2 || runner.prefill_workspace_count() != 1) return fail("metrics or workspace count");
        const auto bytes = runner.workspace_reported_bytes(), tables = runner.row_pointer_table_count();
        if (round == 2) { warm_bytes = bytes; warm_tables = tables; }
        if (round > 2 && (bytes != warm_bytes || tables != warm_tables)) return fail("cache growth after the two-scenario cycle");
        std::cout << "lifecycle_round: " << round << '/' << rounds
                  << " refill=" << (cancel_refill ? "cancel" : "complete")
                  << " paired_decode_steps=" << paired_decode_steps
                  << " accepted=" << metrics.accepted_total << " completed=" << metrics.completed_total
                  << " cancelled=" << metrics.cancelled_total << " released=" << metrics.released_total
                  << " generated=" << metrics.generated_tokens_total << " reported_workspace_bytes=" << bytes
                  << " row_pointer_tables=" << tables << " status=PASS" << std::endl;
    }
    return true;
}
