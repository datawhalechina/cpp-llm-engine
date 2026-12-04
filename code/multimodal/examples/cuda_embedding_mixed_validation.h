// 多模态 CUDA 验收：不同长度 embedding 的取消、补位与工作区复用。
// 职责：对照独立 CPU 生成，检查真实 CUDA 调度和请求释放。
// 边界：输入为原序列的不同长度前缀，不代表不同 HTTP Prompt 或网格组批。
// 验证：cuda_smolvlm_context_inspect 的可选 mixed-length-rounds 模式。
#pragma once

#include "cpp_llm_engine/cuda_embedding_batch_runner.h"
#include "cpp_llm_engine/embedding_request_executor.h"
#include "cpp_llm_engine/model/real_llama_cpu_decoder.h"
#include "cpp_llm_engine/model/real_llama_cuda_model.h"
#include "chapter10_serving/service_core.h"
#include "chapter06_generation/runtime.h"
#include "chapter06_generation/sampler.h"
#include <cuda_runtime_api.h>
#include <functional>
#include <iostream>
#include <memory>
#include <string>
#include <vector>

inline bool validate_mixed_cuda_embeddings(
    const chapter01::RealLlamaCpuModel& cpu_model,
    const cpp_llm_engine::model::RealLlamaCudaModel& cuda_model,
    const cpp_llm_engine::core::DecoderEmbeddingSequence& source,
    const std::function<std::unique_ptr<cpp_llm_engine::model::RealLlamaCudaContext>(
        std::size_t, std::string*)>& create_context,
    cpp_llm_engine::cuda::CudaQuantizedGemvPath path,
    std::size_t generation_limit, std::size_t rounds, bool per_request_capacity) {
    using cpp_llm_engine::EmbeddingRequestExecutor;
    using chapter06_generation::Request;
    using chapter06_generation::TokenSequence;
    std::string error;
    const auto fail = [&](const std::string& reason) {
        std::cerr << "mixed CUDA embedding validation failed: " << reason
                  << " detail=" << error << '\n';
        return false;
    };
    if (source.token_count < 4) return fail("input is too short");
    std::vector<cpp_llm_engine::core::DecoderEmbeddingSequence> inputs(3, source);
    for (std::size_t index = 0; index < inputs.size(); ++index) {
        inputs[index].token_count -= index;
        inputs[index].values.resize(inputs[index].token_count * source.hidden_size);
    }
    chapter06_generation::GenerationConfig config;
    config.max_new_tokens = generation_limit;
    config.max_context_tokens = source.token_count + generation_limit;
    config.eos_token_id = cuda_model.eos_token_id();
    std::vector<std::size_t> capacities;
    for (const auto& input : inputs) capacities.push_back(per_request_capacity
        ? input.token_count + generation_limit : config.max_context_tokens);
    chapter06_generation::Runtime runtime(config);
    chapter06_generation::GreedySampler sampler;
    std::vector<TokenSequence> expected(3);
    for (std::size_t index = 0; index < inputs.size(); ++index) {
        auto executor = EmbeddingRequestExecutor::create(cpu_model.create_context(), inputs[index], &error);
        if (!executor) return fail("CPU executor creation");
        Request request(TokenSequence(inputs[index].token_count, 0));
        runtime.generate(request, sampler, *executor);
        expected[index] = request.generated();
        if (!request.finished() || expected[index].size() < 4) {
            return fail("this overlap workload requires at least four reference tokens");
        }
    }
    cpp_llm_engine::CudaEmbeddingBatchRunner runner(cuda_model,
        cpp_llm_engine::CudaEmbeddingPrefillPath::PackedEqualLength, path);
    chapter10_serving::ServiceCore service(2, 2, {}, {}, {}, &runner);
    std::size_t warm_bytes = 0;
    std::size_t warm_tables = 0;
    for (std::size_t round = 1; round <= rounds; ++round) {
        std::vector<std::unique_ptr<Request>> requests;
        std::vector<std::weak_ptr<EmbeddingRequestExecutor>> executors(3);
        std::vector<std::size_t> final_positions(3, 0);
        for (const auto& input : inputs) requests.push_back(
            std::make_unique<Request>(TokenSequence(input.token_count, 0)));
        const auto admit = [&](std::size_t index) {
            auto context = create_context(capacities[index], &error);
            if (!context || context->capacity_tokens() != capacities[index]) {
                error = "context capacity does not match requested allocation";
                return false;
            }
            auto executor = EmbeddingRequestExecutor::create(
                std::move(context), inputs[index], &error);
            if (!executor) return false;
            executors[index] = executor;
            return service.admit(round * 10 + index, *requests[index], sampler, executor).accepted();
        };
        const auto step = [&]() {
            const auto stats = service.dispatch_step(runtime, 2048);
            for (std::size_t index = 0; index < executors.size(); ++index) {
                if (const auto executor = executors[index].lock()) {
                    final_positions[index] = executor->context_token_count();
                }
                if (requests[index]->failed()) error = requests[index]->failure_reason();
            }
            return stats.scheduled_requests > 0 && error.empty();
        };
        if (!admit(0) || !admit(1) || !step() || !step()) return fail("initial mixed batch");
        if (requests[0]->generated_size() != 2 || requests[1]->generated_size() != 2 ||
            requests[1]->terminal()) return fail("initial overlap was not observed");
        if (!service.cancel(round * 10) || service.release_terminal() != 1 ||
            !executors[0].expired()) return fail("cancelled context release");
        if (!step() || requests[1]->terminal() || !admit(2)) return fail("single decode and refill");
        for (std::size_t step_index = 0; step_index < 2 * generation_limit + 4 &&
             service.inflight_size() != 0; ++step_index) {
            if (!step()) return fail("refilled batch execution");
            service.release_terminal();
        }
        if (!requests[0]->cancelled() || service.inflight_size() != 0 ||
            requests[0]->generated() != TokenSequence(expected[0].begin(), expected[0].begin() + 2)) {
            return fail("cancelled prefix or final inflight count");
        }
        for (std::size_t index = 0; index < 3; ++index) {
            const auto count = index == 0 ? 2 : expected[index].size();
            if (!executors[index].expired() || final_positions[index] != inputs[index].token_count + count - 1 ||
                (index != 0 && (!requests[index]->finished() || requests[index]->generated() != expected[index]))) {
                return fail("tokens, positions, or executor release at index=" + std::to_string(index));
            }
        }
        const auto metrics = service.metrics();
        const auto generated = 2 + expected[1].size() + expected[2].size();
        if (metrics.accepted_total != 3 * round || metrics.completed_total != 2 * round ||
            metrics.cancelled_total != round || metrics.released_total != 3 * round ||
            metrics.generated_tokens_total != generated * round || metrics.failed_total != 0 ||
            metrics.timed_out_total != 0 || runner.workspace_count() != 2 ||
            runner.prefill_workspace_count() != 0) return fail("metrics or workspace shape count");
        if (cudaDeviceSynchronize() != cudaSuccess) return fail("device synchronization");
        std::size_t free_bytes = 0, total_bytes = 0;
        if (cudaMemGetInfo(&free_bytes, &total_bytes) != cudaSuccess) return fail("device memory query");
        const auto bytes = runner.workspace_reported_bytes();
        const auto tables = runner.row_pointer_table_count();
        std::cout << "mixed_cuda_round: " << round << '/' << rounds
                  << " lengths=" << inputs[0].token_count << ',' << inputs[1].token_count << ',' << inputs[2].token_count
                  << " capacity_policy=" << (per_request_capacity ? "per-request" : "shared")
                  << " capacities=" << capacities[0] << ',' << capacities[1] << ',' << capacities[2]
                  << " decode_workspaces=" << runner.workspace_count()
                  << " reported_workspace_bytes=" << bytes << " row_pointer_tables=" << tables
                  << " device_free_bytes=" << free_bytes << " device_total_bytes=" << total_bytes
                  << " accepted=" << metrics.accepted_total << " released=" << metrics.released_total << std::endl;
        if (round == 1) { warm_bytes = bytes; warm_tables = tables; }
        if (bytes != warm_bytes || tables != warm_tables) return fail("workspace cache grew after first complete shape cycle");
    }
    std::cout << "mixed_cuda_embeddings_match: true\n";
    return true;
}
