// Chapter 01/04/06：真实稠密 Decoder 与 llama.cpp 对照入口。
// 职责：复用 RealLlamaCpuModel/Context 执行固定 prompt，只保留验证逻辑。
// 验证：比较 logits、greedy sequence，并检查两个 Context 的 KV 状态隔离。
#include "cpp_llm_engine/model/real_llama_cpu_decoder.h"
#include "cpp_llm_engine/testing/logits_comparison.h"

#if defined(CHAPTER01_COMPARE_LLAMA_CPP)
#include <llama.h>
#endif

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <iomanip>
#include <limits>
#include <string>
#include <utility>
#include <vector>

namespace {

std::vector<std::pair<std::size_t, float>> top_k(const std::vector<float>& logits,
                                                 std::size_t count) {
    return cpp_llm_engine::testing::rank_logits(logits, count);
}

chapter01::TokenId greedy_token(const std::vector<float>& logits) {
    return static_cast<chapter01::TokenId>(
        std::distance(logits.begin(), std::max_element(logits.begin(), logits.end())));
}

void print_tokens(const char* label, const chapter01::TokenSequence& tokens) {
    std::cout << label;
    for (const auto token : tokens) std::cout << ' ' << token;
    std::cout << '\n';
}

#if defined(CHAPTER01_COMPARE_LLAMA_CPP)
struct LlamaLogSilencer {
    LlamaLogSilencer() {
        llama_log_get(&previous_callback, &previous_user_data);
        llama_log_set(quiet, nullptr);
    }

    ~LlamaLogSilencer() {
        llama_log_set(previous_callback, previous_user_data);
    }

    static void quiet(ggml_log_level, const char*, void*) {}

    ggml_log_callback previous_callback = nullptr;
    void* previous_user_data = nullptr;
};

bool llama_reference(const std::string& model_path,
                     const chapter01::TokenSequence& token_ids,
                     std::size_t vocab_size,
                     std::size_t new_token_count,
                     std::vector<std::vector<float>>* step_logits,
                     chapter01::TokenSequence* generated,
                     std::string* error) {
    const LlamaLogSilencer silence_logs;
    std::cout << "llama_reference_source_revision: " << CPP_LLM_REFERENCE_REVISION << '\n'
              << "validation_compiler: " << CPP_LLM_VALIDATION_COMPILER << '\n'
              << "reference_system_info: " << llama_print_system_info() << '\n'
              << "reference_backend: CPU\nreference_kv_type: F32\n"
              << "reference_flash_attention: disabled\n";
    llama_backend_init();
    llama_model_params model_params = llama_model_default_params();
    model_params.n_gpu_layers = 0;
    llama_model* model = llama_model_load_from_file(model_path.c_str(), model_params);
    if (model == nullptr) {
        llama_backend_free();
        *error = "llama.cpp failed to load model";
        return false;
    }
    if (static_cast<std::size_t>(llama_vocab_n_tokens(llama_model_get_vocab(model))) != vocab_size) {
        llama_model_free(model);
        llama_backend_free();
        *error = "reference vocabulary size does not match tutorial model";
        return false;
    }
    llama_context_params context_params = llama_context_default_params();
    context_params.n_ctx = 64;
    context_params.n_batch = static_cast<std::uint32_t>(token_ids.size());
    context_params.n_ubatch = static_cast<std::uint32_t>(token_ids.size());
    context_params.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    context_params.type_k = GGML_TYPE_F32;
    context_params.type_v = GGML_TYPE_F32;
    context_params.no_perf = true;
    llama_context* context = llama_init_from_model(model, context_params);
    if (context == nullptr) {
        llama_model_free(model);
        llama_backend_free();
        *error = "llama.cpp failed to create context";
        return false;
    }
    std::vector<llama_token> tokens(token_ids.begin(), token_ids.end());
    std::cout << "reference_threads: " << llama_n_threads(context) << '\n'
              << "reference_batch_threads: " << llama_n_threads_batch(context) << '\n'
              << "reference_batch_capacity: " << llama_n_batch(context) << '\n'
              << "reference_microbatch_capacity: " << llama_n_ubatch(context) << '\n';
    const llama_batch batch = llama_batch_get_one(
        tokens.data(), static_cast<std::int32_t>(tokens.size()));
    const int decode_status = llama_decode(context, batch);
    const float* reference = decode_status == 0 ? llama_get_logits_ith(context, -1) : nullptr;
    if (reference == nullptr) {
        llama_free(context);
        llama_model_free(model);
        llama_backend_free();
        *error = "llama.cpp failed to decode prompt";
        return false;
    }
    step_logits->clear();
    generated->clear();
    for (std::size_t step = 0; step < new_token_count; ++step) {
        step_logits->emplace_back(reference, reference + vocab_size);
        if (!cpp_llm_engine::testing::finite_logits(step_logits->back())) {
            llama_free(context);
            llama_model_free(model);
            llama_backend_free();
            *error = "llama.cpp returned non-finite logits";
            return false;
        }
        llama_token token = static_cast<llama_token>(greedy_token(step_logits->back()));
        generated->push_back(static_cast<chapter01::TokenId>(token));
        if (step + 1 == new_token_count) break;
        const llama_batch next_batch = llama_batch_get_one(&token, 1);
        if (llama_decode(context, next_batch) != 0) {
            llama_free(context);
            llama_model_free(model);
            llama_backend_free();
            *error = "llama.cpp failed during greedy decode";
            return false;
        }
        reference = llama_get_logits_ith(context, -1);
        if (reference == nullptr) {
            llama_free(context);
            llama_model_free(model);
            llama_backend_free();
            *error = "llama.cpp returned no decode logits";
            return false;
        }
    }
    llama_free(context);
    llama_model_free(model);
    llama_backend_free();
    return true;
}

cpp_llm_engine::testing::LogitsComparison print_logits_comparison(
    const std::vector<float>& actual, const std::vector<float>& reference,
    const std::string& prefix = {}) {
    const auto result = cpp_llm_engine::testing::compare_logits(actual, reference);
    if (!result.valid) {
        std::cout << prefix << "llama_logits_compare: INVALID\n"
                  << prefix << "comparison_error: " << result.error << '\n';
        return result;
    }
    std::cout << prefix << "llama_max_abs_error: " << result.max_abs_error << '\n'
              << prefix << "llama_mean_abs_error: " << result.mean_abs_error << '\n'
              << prefix << "llama_rmse: " << result.rmse << '\n'
              << prefix << "llama_cosine_similarity: " << result.cosine << '\n'
              << prefix << "llama_top1_token_id: " << result.reference_top.front().first << '\n'
              << prefix << "top1_match: " << std::boolalpha
              << (result.actual_top.front().first == result.reference_top.front().first) << '\n'
              << prefix << "top5_overlap: " << result.top_overlap << "/"
              << result.actual_top.size() << '\n'
              << prefix << "llama_logits_compare: " << (result.passed ? "PASS" : "FAIL") << '\n';
    for (std::size_t rank = 0; rank < result.actual_top.size(); ++rank) {
        std::cout << prefix << "actual_top_" << rank << ": token_id="
                  << result.actual_top[rank].first << " logit=" << result.actual_top[rank].second << '\n'
                  << prefix << "reference_top_" << rank << ": token_id="
                  << result.reference_top[rank].first << " logit=" << result.reference_top[rank].second << '\n';
    }
    if (result.actual_top.size() > 1) {
        std::cout << prefix << "actual_top1_margin: "
                  << double(result.actual_top[0].second) - result.actual_top[1].second << '\n'
                  << prefix << "reference_top1_margin: "
                  << double(result.reference_top[0].second) - result.reference_top[1].second << '\n';
    }
    const auto actual_id = result.actual_top.front().first;
    const auto reference_id = result.reference_top.front().first;
    for (const auto id : {actual_id, reference_id}) {
        std::cout << prefix << "winner_candidate: token_id=" << id
                  << " actual_logit=" << actual[id]
                  << " reference_logit=" << reference[id] << '\n';
        if (actual_id == reference_id) break;
    }
    return result;
}
#endif

}  // namespace

int main(int argc, char** argv) {
    std::cout << std::setprecision(std::numeric_limits<float>::max_digits10);
    if (argc < 2 || argc > 4) {
        std::cerr << "usage: gguf_decoder_multilayer <model.gguf> [layer_count] "
                     "[--single-token]\n";
        return 2;
    }
    const std::string model_path = argv[1];
    const std::size_t layer_count = argc >= 3
        ? static_cast<std::size_t>(std::stoul(argv[2])) : 2;
    const bool single_token = argc == 4 && std::string(argv[3]) == "--single-token";
    if (argc == 4 && !single_token) {
        std::cerr << "unknown option: " << argv[3] << '\n';
        return 2;
    }
    std::string error;
    auto model = chapter01::RealLlamaCpuModel::load(model_path, layer_count, &error);
    if (model == nullptr) {
        std::cerr << "model load failed: " << error << '\n';
        return 1;
    }
    auto context = model->create_context();
    const auto decoder_contract = model->decoder_contract();
    if (!decoder_contract.validate().is_ok() ||
        decoder_contract.layer_count != layer_count) {
        std::cerr << "decoder contract does not match loaded model\n";
        return 1;
    }

    chapter01::TokenSequence token_ids = model->architecture() == "qwen3"
        ? chapter01::TokenSequence{9707, 1207, 16948, 18}
        : chapter01::TokenSequence{15043, 18439, 1460, 29931, 5288, 29874};
    if (single_token) token_ids.resize(1);
    std::cout << "validation_model_path: " << model_path << '\n';
    print_tokens("validation_prompt_tokens:", token_ids);
    cpp_llm_engine::core::DecoderEmbeddingSequence prompt_embeddings;
    if (!model->embed_tokens(token_ids, &prompt_embeddings, &error)) {
        std::cerr << "token embedding failed: " << error << '\n';
        return 1;
    }
    std::vector<float> logits;
    if (!context->prefill(token_ids, &logits, &error)) {
        std::cerr << "decoder prefill failed: " << error << '\n';
        return 1;
    }
    if (!cpp_llm_engine::testing::finite_logits(logits)) {
        std::cerr << "decoder returned empty or non-finite logits\n";
        return 1;
    }
    const auto stats = context->stats();
    auto isolated_context = model->create_context();
    std::vector<float> isolated_logits;
    cpp_llm_engine::core::DecoderExecutionContext* execution = isolated_context.get();
    const auto context_contract = execution->model_contract();
    if (!context_contract.validate().is_ok() ||
        context_contract.vocab_size != decoder_contract.vocab_size ||
        context_contract.layer_count != decoder_contract.layer_count ||
        context_contract.layer.hidden_size != decoder_contract.layer.hidden_size) {
        std::cerr << "context contract does not match model contract\n";
        return 1;
    }
    const auto isolated_status = execution->prefill_tokens(token_ids, &isolated_logits);
    if (!isolated_status.is_ok()) {
        std::cerr << "isolated context prefill failed: "
                  << isolated_status.message() << '\n';
        return 1;
    }
    auto embedding_context = model->create_context();
    std::vector<float> embedding_logits;
    const auto embedding_status = embedding_context->prefill_embeddings(
        prompt_embeddings, &embedding_logits);
    if (!embedding_status.is_ok()) {
        std::cerr << "embedding prefill failed: " << embedding_status.message() << '\n';
        return 1;
    }
    const bool embedding_prefill_match = embedding_logits == logits &&
        embedding_context->token_count() == token_ids.size();
    auto invalid_embeddings = prompt_embeddings;
    --invalid_embeddings.hidden_size;
    const auto invalid_embedding_status = embedding_context->prefill_embeddings(
        invalid_embeddings, &embedding_logits);
    const bool invalid_embedding_rejected = !invalid_embedding_status.is_ok();
    const bool contexts_isolated = context->stats().token_count == token_ids.size() &&
        execution->token_count() == token_ids.size() &&
        logits == isolated_logits;
    const auto candidates = top_k(logits, 5);
    std::cout << "architecture: " << model->architecture() << '\n'
              << "model_layer_count: " << stats.model_layer_count << '\n'
              << "layer_count: " << stats.loaded_layer_count << '\n'
              << "token_count: " << stats.token_count << '\n'
              << "rope_dim: " << stats.rope_dimension << '\n'
              << "rope_freq_base: " << stats.rope_frequency_base << '\n'
              << "kv_cache_tokens_per_layer: " << stats.token_count << '\n'
              << "attention_score_count: " << stats.attention_score_count << '\n'
              << "logits_size: " << logits.size() << '\n'
              << "logits_finite: true\n"
              << "decoder_contract: PASS\n"
              << "execution_contract: PASS\n"
              << "embedding_prefill_match: "
              << (embedding_prefill_match ? "PASS" : "FAIL") << '\n'
              << "invalid_embedding_rejected: "
              << (invalid_embedding_rejected ? "PASS" : "FAIL") << '\n'
              << "context_isolation: " << (contexts_isolated ? "PASS" : "FAIL") << '\n';
    if (!contexts_isolated || !embedding_prefill_match || !invalid_embedding_rejected) return 1;
    for (std::size_t rank = 0; rank < candidates.size(); ++rank) {
        std::cout << "top_" << rank << "_token_id: " << candidates[rank].first
                  << " logit: " << candidates[rank].second << '\n';
    }
    std::cout << "decoder_logits: ready\n";

#if defined(CHAPTER01_COMPARE_LLAMA_CPP)
    if (stats.loaded_layer_count == stats.model_layer_count) {
        std::vector<std::vector<float>> reference_steps;
        chapter01::TokenSequence reference_tokens;
        if (!llama_reference(model_path, token_ids, model->vocab_size(), 4,
                             &reference_steps, &reference_tokens, &error)) {
            std::cerr << "llama.cpp logits comparison failed: " << error << '\n';
            return 1;
        }
        if (reference_steps.size() != reference_tokens.size() || reference_steps.empty()) {
            std::cerr << "reference step count does not match generated tokens\n";
            return 1;
        }
        const bool initial_passed = print_logits_comparison(logits, reference_steps.front()).passed;
        auto teacher_context = model->create_context();
        std::vector<float> teacher_logits;
        if (!teacher_context || !teacher_context->prefill(token_ids, &teacher_logits, &error)) {
            std::cerr << "same-history prefill failed: " << error << '\n';
            return 1;
        }
        bool teacher_passed = true;
        bool teacher_valid = true;
        std::size_t first_rank_divergence = reference_steps.size();
        for (std::size_t step = 0; step < reference_steps.size(); ++step) {
            const auto compared = print_logits_comparison(
                teacher_logits, reference_steps[step], "teacher_step_" + std::to_string(step) + "_");
            teacher_passed = teacher_passed && compared.passed;
            if (!compared.valid) {
                teacher_valid = false;
                break;
            }
            if (first_rank_divergence == reference_steps.size() &&
                compared.actual_top.front().first != compared.reference_top.front().first) {
                first_rank_divergence = step;
            }
            // 双方下一步使用同一个参考词元，避免自由生成分叉改变比较输入。
            if (step + 1 < reference_steps.size() &&
                !teacher_context->decode(reference_tokens[step], &teacher_logits, &error)) {
                std::cerr << "same-history decode failed: " << error << '\n';
                return 1;
            }
        }
        std::cout << "teacher_forced_logits_match: " << std::boolalpha << teacher_passed << '\n'
                  << "teacher_forced_inputs_valid: " << teacher_valid << '\n'
                  << "first_same_history_top1_divergence: ";
        if (first_rank_divergence == reference_steps.size()) std::cout << "none\n";
        else std::cout << first_rank_divergence << '\n';
        std::cout << "teacher_forced_threshold_policy: diagnostic-only; prefill thresholds\n";
        if (!teacher_passed) {
            std::cerr << "WARNING: same-history logits exceed prefill thresholds; "
                         "inspect per-step values before defining decode tolerances\n";
        }
        chapter01::TokenSequence actual_tokens;
        std::vector<float> next_logits = logits;
        std::size_t first_free_divergence = reference_tokens.size();
        for (std::size_t step = 0; step < reference_tokens.size(); ++step) {
            if (!cpp_llm_engine::testing::finite_logits(next_logits)) {
                std::cerr << "decoder greedy generation returned non-finite logits\n";
                return 1;
            }
            const auto token = greedy_token(next_logits);
            actual_tokens.push_back(token);
            if (first_free_divergence == reference_tokens.size() && token != reference_tokens[step]) {
                first_free_divergence = step;
                print_logits_comparison(next_logits, reference_steps[step], "first_free_divergence_");
            }
            if (step + 1 < reference_tokens.size() &&
                !context->decode(token, &next_logits, &error)) {
                std::cerr << "decoder greedy generation failed: " << error << '\n';
                return 1;
            }
        }
        print_tokens("decoder_greedy_tokens:", actual_tokens);
        print_tokens("llama_greedy_tokens:", reference_tokens);
        const bool sequence_matches = actual_tokens == reference_tokens;
        std::cout << "greedy_sequence_match: " << std::boolalpha
                  << sequence_matches << '\n';
        std::cout << "first_free_generation_divergence: ";
        if (first_free_divergence == reference_tokens.size()) std::cout << "none\n";
        else std::cout << first_free_divergence << '\n';
        std::cout << "validation_policy: strict-sequence; no near-tie exemption\n";
        const bool validation_passed = initial_passed && teacher_valid && sequence_matches;
        std::cout << "decoder_validation: " << (validation_passed ? "PASS" : "FAIL") << '\n';
        if (!validation_passed) return 1;
    } else {
        std::cout << "llama_logits_compare: skipped (requires full layer count)\n";
    }
#endif
    return 0;
}
