// 多模态 CUDA：真实视觉 embedding 接入 SmolVLM CUDA 语言 Context。
#include "cpp_llm_engine/cuda/cuda_execution_context.h"
#include "cpp_llm_engine/model/real_llama_cpu_decoder.h"
#include "cpp_llm_engine/model/real_llama_cuda_model.h"
#include "multimodal/cuda_vision_pipeline.h"
#include "multimodal/image.h"
#include "multimodal/image_preprocessor.h"
#include "multimodal/http_request.h"
#include "multimodal/input_embedding.h"
#include "multimodal/mmproj_schema.h"
#include "multimodal/smolvlm_prompt.h"

#include <cuda_profiler_api.h>

#ifdef CPP_LLM_MULTIMODAL_HAS_REAL_TOKENIZER
#include "chapter06_generation/request.h"
#include "chapter06_generation/runtime.h"
#include "chapter06_generation/sampler.h"
#include "cpp_llm_engine/cuda_embedding_batch_runner.h"
#include "cpp_llm_engine/embedding_request_executor.h"
#include "real_tokenizer.h"
#endif
#ifdef CPP_LLM_MULTIMODAL_HAS_SERVICE
#include "chapter10_serving/http_adapter.h"
#include "cuda_embedding_mixed_validation.h"
#include "cuda_embedding_lifecycle_validation.h"
#include "cuda_http_refill_gate.h"
#include "smolvlm_http_validation.h"
#endif

#include <algorithm>
#include <chrono>
#include <charconv>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <sstream>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

namespace {

#ifdef CPP_LLM_MULTIMODAL_HAS_SERVICE
class RecordingWriter final : public chapter10_serving::ResponseWriter {
public:
    bool write_headers(const chapter10_serving::ResponseHead& value) override {
        head = value;
        headers_written = true;
        return true;
    }

    chapter10_serving::WriteResult write_event(std::string_view event) override {
        body += event;
        return chapter10_serving::WriteResult::ok;
    }

    void finish() override { finished = true; }
    bool client_connected() const override { return true; }

    chapter10_serving::ResponseHead head;
    std::string body;
    bool headers_written = false;
    bool finished = false;
};

std::string base64_encode(const std::vector<std::uint8_t>& bytes) {
    static constexpr char kAlphabet[] =
        "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::string encoded;
    encoded.reserve((bytes.size() + 2) / 3 * 4);
    for (std::size_t offset = 0; offset < bytes.size(); offset += 3) {
        const std::uint32_t first = bytes[offset];
        const std::uint32_t second =
            offset + 1 < bytes.size() ? bytes[offset + 1] : 0;
        const std::uint32_t third =
            offset + 2 < bytes.size() ? bytes[offset + 2] : 0;
        const std::uint32_t bits = (first << 16U) | (second << 8U) | third;
        encoded.push_back(kAlphabet[(bits >> 18U) & 0x3fU]);
        encoded.push_back(kAlphabet[(bits >> 12U) & 0x3fU]);
        encoded.push_back(
            offset + 1 < bytes.size() ? kAlphabet[(bits >> 6U) & 0x3fU] : '=');
        encoded.push_back(
            offset + 2 < bytes.size() ? kAlphabet[bits & 0x3fU] : '=');
    }
    return encoded;
}

std::string json_escape(const std::string& value) {
    std::string escaped;
    for (const char ch : value) {
        switch (ch) {
            case '"': escaped += "\\\""; break;
            case '\\': escaped += "\\\\"; break;
            case '\n': escaped += "\\n"; break;
            case '\r': escaped += "\\r"; break;
            case '\t': escaped += "\\t"; break;
            default: escaped.push_back(ch); break;
        }
    }
    return escaped;
}

std::string service_request_body(
    std::size_t request_id,
    const multimodal::RgbImage& image,
    const std::string& prompt) {
    std::ostringstream ppm;
    ppm << "P6\n" << image.width << ' ' << image.height << "\n255\n";
    const std::string header = ppm.str();
    std::vector<std::uint8_t> bytes(header.begin(), header.end());
    bytes.insert(bytes.end(), image.pixels.begin(), image.pixels.end());
    std::ostringstream body;
    body << "{\"request_id\":" << request_id
         << ",\"prompt\":\"" << json_escape(prompt)
         << "\",\"image_media_type\":\"image/ppm\",\"image_base64\":\""
         << base64_encode(bytes) << "\"}";
    return body.str();
}

std::string token_array_json(const chapter01::TokenSequence& tokens) {
    std::ostringstream output;
    output << "\"generated_token_ids\":[";
    for (std::size_t index = 0; index < tokens.size(); ++index) {
        if (index != 0) output << ',';
        output << tokens[index];
    }
    output << ']';
    return output.str();
}

bool contains_tokens_in_order(
    const std::string& text,
    const chapter01::TokenSequence& tokens) {
    std::size_t position = 0;
    for (const auto token : tokens) {
        const std::string marker = "\"token\":" + std::to_string(token);
        position = text.find(marker, position);
        if (position == std::string::npos) return false;
        position += marker.size();
    }
    return true;
}

#endif

}  // namespace

static int run_validation(int argc, char** argv) {
    if (argc < 4) {
        std::cerr << "usage: multimodal_cuda_smolvlm_context_inspect "
                     "<mmproj.gguf> <model.gguf> <image> "
                     "[--full-tile | --mixed-prompt <question> | "
                     "--mixed-service <question>] "
                     "[--service-batch <positive integer>] "
                     "[--validation-runs <1..16>] "
                     "[--service-rounds <1..16>] "
                     "[--generation-tokens <4..32>] "
                     "[--mixed-length-rounds <1..16>] "
                     "[--mixed-context-capacity shared|per-request] "
                     "[--service-alternate-question <question>] "
                     "[--service-alternate-image <path>] "
                     "[--lifecycle-rounds <2..16>] "
                     "[--http-stop-token <nonnegative token ID>] "
                     "[--http-refill] "
                     "[--vision-gemv adaptive|q8-warp] "
                     "[--language-gemv adaptive|q8-warp] "
                     "[--vision-attention three-stage|warp-softmax|cooperative]\n";
        return 2;
    }
    bool service_mode = false;
    bool mixed_prompt = false;
    bool full_tile = false;
    std::size_t service_batch_size = 2;
    std::size_t service_rounds = 1;
    bool service_rounds_seen = false;
    std::size_t generation_tokens = 4;
    std::size_t mixed_length_rounds = 0;
    bool mixed_length_seen = false;
    bool mixed_per_request_capacity = false;
    bool mixed_capacity_seen = false;
    bool generation_tokens_seen = false;
    std::string question;
    std::string alternate_question;
    bool alternate_seen = false;
    std::string alternate_image_path;
    bool alternate_image_seen = false;
    std::size_t lifecycle_rounds = 0;
    bool lifecycle_seen = false;
    chapter01::TokenId http_stop_token = 0;
    bool http_stop_seen = false;
    bool http_refill = false;
    std::string vision_gemv_path = "q8-warp";
    std::string language_gemv_path = "q8-warp";
    std::string vision_attention_path = "three-stage";
    int option_index = 4;
    if (option_index < argc && std::string_view(argv[option_index]) == "--full-tile") {
        full_tile = true;
        ++option_index;
    } else if (option_index < argc &&
               (std::string_view(argv[option_index]) == "--mixed-prompt" ||
                std::string_view(argv[option_index]) == "--mixed-service")) {
        service_mode = std::string_view(argv[option_index]) == "--mixed-service";
        mixed_prompt = true;
        full_tile = true;
        ++option_index;
        if (option_index >= argc) {
            std::cerr << "mixed prompt mode requires a question\n";
            return 2;
        }
        question = argv[option_index++];
    }
    while (option_index < argc) {
        const std::string_view option = argv[option_index++];
        if (option == "--service-batch" && option_index < argc) {
            try {
                service_batch_size = std::stoull(argv[option_index++]);
            } catch (const std::exception&) {
                service_batch_size = 0;
            }
            if (!service_mode || service_batch_size == 0 ||
                service_batch_size > 16) {
                std::cerr << "service batch size must be between 1 and 16\n";
                return 2;
            }
        } else if (option == "--service-rounds" && option_index < argc) {
            const std::string_view value(argv[option_index++]);
            const auto parsed = std::from_chars(
                value.data(), value.data() + value.size(), service_rounds);
            if (!service_mode || service_rounds_seen || parsed.ec != std::errc{} ||
                parsed.ptr != value.data() + value.size() ||
                service_rounds == 0 || service_rounds > 16) {
                std::cerr << "service rounds requires mixed service mode and one count between 1 and 16\n";
                return 2;
            }
            service_rounds_seen = true;
        } else if (option == "--mixed-length-rounds" && option_index < argc) {
            const std::string_view value(argv[option_index++]);
            const auto parsed = std::from_chars(value.data(), value.data() + value.size(), mixed_length_rounds);
            if (!service_mode || mixed_length_seen || parsed.ec != std::errc{} ||
                parsed.ptr != value.data() + value.size() || mixed_length_rounds == 0 || mixed_length_rounds > 16) {
                std::cerr << "mixed length rounds requires one count between 1 and 16 in service mode\n";
                return 2;
            }
            mixed_length_seen = true;
        } else if (option == "--mixed-context-capacity" && option_index < argc) {
            const std::string_view value(argv[option_index++]);
            if (!service_mode || mixed_capacity_seen || (value != "shared" && value != "per-request")) {
                std::cerr << "mixed context capacity requires shared or per-request in service mode\n";
                return 2;
            }
            mixed_capacity_seen = true;
            mixed_per_request_capacity = value == "per-request";
        } else if (option == "--service-alternate-question" && option_index < argc) {
            alternate_question = argv[option_index++];
            if (!service_mode || alternate_seen || alternate_question.empty() || alternate_question == question) {
                std::cerr << "alternate question must be distinct and nonempty in service mode\n";
                return 2;
            }
            alternate_seen = true;
        } else if (option == "--service-alternate-image" && option_index < argc) {
            alternate_image_path = argv[option_index++];
            if (!service_mode || alternate_image_seen || alternate_image_path.empty()) {
                std::cerr << "alternate image requires one nonempty path in service mode\n";
                return 2;
            }
            alternate_image_seen = true;
        } else if (option == "--lifecycle-rounds" && option_index < argc) {
            const std::string_view value(argv[option_index++]);
            const auto parsed = std::from_chars(value.data(), value.data() + value.size(), lifecycle_rounds);
            if (lifecycle_seen || parsed.ec != std::errc{} || parsed.ptr != value.data() + value.size() ||
                lifecycle_rounds < 2 || lifecycle_rounds > 16) {
                std::cerr << "lifecycle rounds requires one count between 2 and 16\n";
                return 2;
            }
            lifecycle_seen = true;
        } else if (option == "--http-stop-token" && option_index < argc) {
            const std::string_view value(argv[option_index++]);
            const auto parsed = std::from_chars(value.data(), value.data() + value.size(), http_stop_token);
            if (http_stop_seen || parsed.ec != std::errc{} || parsed.ptr != value.data() + value.size() || http_stop_token < 0) {
                std::cerr << "HTTP stop token requires one nonnegative token ID\n";
                return 2;
            }
            http_stop_seen = true;
        } else if (option == "--http-refill") {
            if (http_refill) { std::cerr << "HTTP refill option must appear once\n"; return 2; }
            http_refill = true;
        } else if (option == "--generation-tokens" && option_index < argc) {
            const std::string_view value(argv[option_index++]);
            const auto parsed = std::from_chars(
                value.data(), value.data() + value.size(), generation_tokens);
            if (!mixed_prompt || generation_tokens_seen || parsed.ec != std::errc{} ||
                parsed.ptr != value.data() + value.size() ||
                generation_tokens < 4 || generation_tokens > 32) {
                std::cerr << "generation tokens requires mixed prompt mode and one count between 4 and 32\n";
                return 2;
            }
            generation_tokens_seen = true;
        } else if ((option == "--vision-gemv" || option == "--language-gemv") &&
                   option_index < argc) {
            auto& selected = option == "--vision-gemv"
                ? vision_gemv_path : language_gemv_path;
            selected = argv[option_index++];
            if (selected != "adaptive" && selected != "q8-warp") {
                std::cerr << "GEMV path must be adaptive or q8-warp\n";
                return 2;
            }
        } else if (option == "--vision-attention" && option_index < argc) {
            vision_attention_path = argv[option_index++];
            if (vision_attention_path != "three-stage" &&
                vision_attention_path != "warp-softmax" &&
                vision_attention_path != "cooperative") {
                std::cerr << "vision attention path must be three-stage, warp-softmax, or cooperative\n";
                return 2;
            }
        } else {
            std::cerr << "unknown SmolVLM context option: " << option << '\n';
            return 2;
        }
    }
    if (alternate_seen && (service_batch_size != 2 || service_rounds < 4 || mixed_length_rounds != 0)) {
        std::cerr << "alternate question requires batch 2, at least four service rounds, and no prefix-mixed validation\n";
        return 2;
    }
    if (alternate_image_seen && (alternate_seen || service_batch_size != 2 ||
        service_rounds < 4 || mixed_length_rounds != 0)) {
        std::cerr << "alternate image requires batch 2, four service rounds, a fixed question and no prefix-mixed validation\n";
        return 2;
    }
    if (mixed_capacity_seen && mixed_length_rounds == 0) {
        std::cerr << "mixed context capacity requires --mixed-length-rounds\n";
        return 2;
    }
    if (lifecycle_seen && (!alternate_image_seen || generation_tokens < 8)) {
        std::cerr << "lifecycle validation requires alternate images and at least eight generation tokens\n";
        return 2;
    }
    if (http_stop_seen && (!alternate_image_seen || generation_tokens < 8)) {
        std::cerr << "HTTP stop validation requires alternate images and at least eight generation tokens\n";
        return 2;
    }
    if (http_refill && !http_stop_seen) {
        std::cerr << "HTTP refill requires HTTP stop validation\n";
        return 2;
    }
    if (!service_mode && service_batch_size != 2) {
        std::cerr << "service batch size requires mixed service mode\n";
        return 2;
    }
    if (service_mode && question.empty()) {
        std::cerr << "mixed service mode requires a question\n";
        return 2;
    }
    if (mixed_prompt && question.empty()) {
        std::cerr << "mixed prompt mode requires a question\n";
        return 2;
    }
    if (!mixed_prompt && !full_tile && argc > 4) {
        std::cerr << "vision GEMV selection requires a vision execution mode\n";
        return 2;
    }
    if (service_batch_size == 0 || service_batch_size > 16) {
            std::cerr << "service batch size must be between 1 and 16\n";
            return 2;
    }
    const std::string mmproj_path = argv[1];
    const std::string model_path = argv[2];

    chapter01::GgufModelIndex index;
    multimodal::VisionModelConfig config;
    multimodal::VisionTensorLayout layout;
    std::string error;
    if (!chapter01::GgufReader::read_index(mmproj_path, &index, &error) ||
        !multimodal::MmprojSchema::config_from_gguf(
            index.metadata, &config, &error) ||
        !multimodal::MmprojSchema::validate_gguf(
            config, index, &layout, &error)) {
        std::cerr << "mmproj schema failed: " << error << '\n';
        return 1;
    }
    if (config.image_size > static_cast<std::size_t>(
            std::numeric_limits<int>::max()) ||
        config.patch_size > static_cast<std::size_t>(
            std::numeric_limits<int>::max())) {
        std::cerr << "vision shape exceeds preprocessor range\n";
        return 1;
    }

    multimodal::RgbImage image;
    if (!multimodal::load_rgb_image(argv[3], &image, &error)) {
        std::cerr << "image load failed: " << error << '\n';
        return 1;
    }
    const multimodal::ImagePreprocessorConfig preprocess{
        static_cast<int>(config.image_size),
        static_cast<int>(config.image_size),
        static_cast<int>(config.patch_size),
        static_cast<int>(config.patch_size),
        config.image_mean, config.image_std};
    multimodal::PreprocessedImage prepared;
    if (!multimodal::preprocess_image(
            image, preprocess, &prepared, &error)) {
        std::cerr << "image preprocess failed: " << error << '\n';
        return 1;
    }

    const std::size_t source_grid = config.image_size / config.patch_size;
    const std::size_t selected_grid =
        full_tile ? source_grid : config.merge_size;
    const std::size_t visual_tokens =
        (selected_grid / config.merge_size) *
        (selected_grid / config.merge_size);
    multimodal::PatchTensor selected;
    selected.patch_count = static_cast<int>(selected_grid * selected_grid);
    selected.patch_values = prepared.patches.patch_values;
    selected.values.reserve(
        static_cast<std::size_t>(selected.patch_count) *
        static_cast<std::size_t>(selected.patch_values));
    std::vector<std::size_t> positions;
    positions.reserve(static_cast<std::size_t>(selected.patch_count));
    for (std::size_t y = 0; y < selected_grid; ++y) {
        for (std::size_t x = 0; x < selected_grid; ++x) {
            const std::size_t position = y * source_grid + x;
            positions.push_back(position);
            const auto begin = prepared.patches.values.begin() +
                position * static_cast<std::size_t>(selected.patch_values);
            selected.values.insert(
                selected.values.end(), begin, begin + selected.patch_values);
        }
    }

    using cpp_llm_engine::core::DType;
    using cpp_llm_engine::cuda::CudaExecutionContext;
    using cpp_llm_engine::cuda::CudaTensor;
    CudaExecutionContext vision_context;
    multimodal::CudaSmolvlmVisionPipeline pipeline;
    CudaTensor visual_output;
    auto status = CudaExecutionContext::create(&vision_context);
    const auto vision_attention_kernel_path = vision_attention_path == "warp-softmax"
        ? cpp_llm_engine::cuda::CudaVisionAttentionPath::WarpSoftmax
        : vision_attention_path == "cooperative"
            ? cpp_llm_engine::cuda::CudaVisionAttentionPath::CooperativeThreeStage
            : cpp_llm_engine::cuda::CudaVisionAttentionPath::ThreeStage;
    if (status.is_ok()) vision_context.set_vision_attention_path(vision_attention_kernel_path);
    if (status.is_ok() && vision_gemv_path == "q8-warp") {
        vision_context.set_quantized_gemv_path(
            cpp_llm_engine::cuda::CudaQuantizedGemvPath::AdaptiveQ8Warp);
    }
    if (status.is_ok()) {
        status = multimodal::CudaSmolvlmVisionPipeline::upload_gguf(
            &vision_context, mmproj_path, index, config, layout, &pipeline);
    }
    if (status.is_ok()) status = CudaTensor::create_contiguous(
        {visual_tokens, config.projection_dim}, DType::Float32, &visual_output);
    if (status.is_ok()) status = pipeline.forward(
        &vision_context, selected, positions, selected_grid, selected_grid,
        &visual_output);
    std::vector<float> visual_embedding(
        visual_tokens * config.projection_dim);
    if (status.is_ok()) status = vision_context.download(
        visual_output, visual_embedding.data(),
        visual_embedding.size() * sizeof(float));
    if (status.is_ok()) status = vision_context.synchronize();
    if (!status.is_ok()) {
        std::cerr << "CUDA vision pipeline failed: " << status.message() << '\n';
        return 1;
    }

    float vision_reference_max_error = 0.0F;
    if (vision_attention_path != "three-stage") {
        vision_context.set_vision_attention_path(
            cpp_llm_engine::cuda::CudaVisionAttentionPath::ThreeStage);
        status = pipeline.forward(
            &vision_context, selected, positions, selected_grid, selected_grid,
            &visual_output);
        std::vector<float> reference(visual_embedding.size());
        if (status.is_ok()) status = vision_context.download(
            visual_output, reference.data(), reference.size() * sizeof(float));
        if (status.is_ok()) status = vision_context.synchronize();
        if (!status.is_ok()) {
            std::cerr << "CUDA vision baseline failed: " << status.message() << '\n';
            return 1;
        }
        for (std::size_t index = 0; index < reference.size(); ++index) {
            const float difference = std::fabs(reference[index] - visual_embedding[index]);
            if (!std::isfinite(difference)) {
                std::cerr << "CUDA vision candidate contains non-finite values\n";
                return 1;
            }
            vision_reference_max_error = std::max(vision_reference_max_error, difference);
        }
        if (vision_reference_max_error > 1.0e-3F) {
            std::cerr << "CUDA vision candidate differs from baseline: "
                      << vision_reference_max_error << '\n';
            return 1;
        }
        vision_context.set_vision_attention_path(vision_attention_kernel_path);
    }

    auto cpu_model = chapter01::RealLlamaCpuModel::load(model_path, 0, &error);
    auto cuda_model = cpp_llm_engine::model::RealLlamaCudaModel::load(
        model_path, 0, &error);
    if (cpu_model == nullptr || cuda_model == nullptr ||
        cuda_model->hidden_size() != config.projection_dim) {
        std::cerr << "SmolVLM decoder load failed: " << error << '\n';
        return 1;
    }
    const auto language_kernel_path = language_gemv_path == "q8-warp"
        ? cpp_llm_engine::cuda::CudaQuantizedGemvPath::AdaptiveQ8Warp
        : cpp_llm_engine::cuda::CudaQuantizedGemvPath::Adaptive;
    const auto create_language_context = [&](std::size_t capacity,
                                             std::string* context_error) {
        auto context = cuda_model->create_context(capacity, context_error);
        if (context != nullptr) context->set_quantized_gemv_path(language_kernel_path);
        return context;
    };
    cpp_llm_engine::core::DecoderEmbeddingSequence embeddings{
        visual_tokens, config.projection_dim, visual_embedding};
    std::size_t text_tokens = 0;
    std::size_t prompt_prefix_tokens = 0;
    std::size_t prompt_suffix_tokens = 0;
#ifdef CPP_LLM_MULTIMODAL_HAS_REAL_TOKENIZER
    std::unique_ptr<chapter01::RealTokenizer> tokenizer;
#endif
    if (mixed_prompt) {
#ifdef CPP_LLM_MULTIMODAL_HAS_REAL_TOKENIZER
        multimodal::SmolvlmPromptChunks prompt;
        if (!multimodal::build_smolvlm_single_turn_prompt(
                question, 0, 0, &prompt, &error) || prompt.visual_count != 1) {
            std::cerr << "SmolVLM prompt assembly failed: " << error << '\n';
            return 1;
        }
        tokenizer = chapter01::RealTokenizer::load(model_path, &error);
        if (tokenizer == nullptr) {
            std::cerr << "SmolVLM tokenizer load failed: " << error << '\n';
            return 1;
        }
        chapter01::TokenSequence prompt_tokens;
        std::vector<std::size_t> placeholder_positions;
        for (const auto& chunk : prompt.chunks) {
            if (chunk.kind == multimodal::PromptChunkKind::Text) {
                const auto tokens = tokenizer->encode(chunk.text, false, true);
                prompt_tokens.insert(
                    prompt_tokens.end(), tokens.begin(), tokens.end());
            } else {
                placeholder_positions.push_back(prompt_tokens.size());
                prompt_tokens.push_back(0);
            }
        }
        if (placeholder_positions.size() != 1) {
            std::cerr << "SmolVLM mixed prompt requires one visual placeholder\n";
            return 1;
        }
        prompt_prefix_tokens = placeholder_positions.front();
        prompt_suffix_tokens =
            prompt_tokens.size() - placeholder_positions.front() - 1;
        text_tokens = prompt_tokens.size() - 1;
        cpp_llm_engine::core::DecoderEmbeddingSequence text_embeddings;
        if (!cpu_model->embed_tokens(prompt_tokens, &text_embeddings, &error)) {
            std::cerr << "SmolVLM text embedding failed: " << error << '\n';
            return 1;
        }
        multimodal::MultimodalEmbeddingSequence sequence;
        const multimodal::FloatMatrix text_matrix{
            text_embeddings.token_count,
            text_embeddings.hidden_size,
            std::move(text_embeddings.values)};
        const multimodal::FloatMatrix visual_matrix{
            visual_tokens, config.projection_dim, std::move(visual_embedding)};
        if (!multimodal::compose_multimodal_embeddings(
                text_matrix,
                {{placeholder_positions.front(), visual_matrix}},
                &sequence,
                &error)) {
            std::cerr << "SmolVLM mixed embedding assembly failed: " << error << '\n';
            return 1;
        }
        embeddings = {
            sequence.embeddings.rows,
            sequence.embeddings.cols,
            std::move(sequence.embeddings.values)};
#else
        std::cerr << "mixed prompt requires "
                     "MULTIMODAL_ENABLE_LLAMA_CPP_TOKENIZER=ON\n";
        return 1;
#endif
    }

    auto cpu_context = cpu_model->create_context();
    auto cuda_context = create_language_context(embeddings.token_count + generation_tokens, &error);
    if (cpu_context == nullptr || cuda_context == nullptr) {
        std::cerr << "SmolVLM context creation failed: " << error << '\n';
        return 1;
    }
    std::vector<float> cpu_logits;
    std::vector<float> cuda_logits;
    const auto cpu_status = cpu_context->prefill_embeddings(
        embeddings, &cpu_logits);
    const auto cuda_status = cuda_context->prefill_embeddings(
        embeddings, &cuda_logits);
    if (!cpu_status.is_ok() || !cuda_status.is_ok()) {
        std::cerr << "SmolVLM embedding prefill failed: "
                  << (cpu_status.is_ok() ? cuda_status.message()
                                         : cpu_status.message())
                  << '\n';
        return 1;
    }

    float maximum_error = 0.0F;
    double dot = 0.0;
    double cpu_square = 0.0;
    double cuda_square = 0.0;
    for (std::size_t value = 0; value < cpu_logits.size(); ++value) {
        maximum_error = std::max(
            maximum_error,
            std::fabs(cpu_logits[value] - cuda_logits[value]));
        dot += static_cast<double>(cpu_logits[value]) * cuda_logits[value];
        cpu_square += static_cast<double>(cpu_logits[value]) * cpu_logits[value];
        cuda_square += static_cast<double>(cuda_logits[value]) * cuda_logits[value];
    }
    const double cosine = dot / std::sqrt(cpu_square * cuda_square);
    const auto cpu_top = std::max_element(cpu_logits.begin(), cpu_logits.end());
    const auto cuda_top = std::max_element(cuda_logits.begin(), cuda_logits.end());
    const auto cpu_token = std::distance(cpu_logits.begin(), cpu_top);
    const auto cuda_token = std::distance(cuda_logits.begin(), cuda_top);
    bool matched = cpu_logits.size() == cuda_logits.size() &&
        std::isfinite(maximum_error) && std::isfinite(cosine) &&
        cosine >= 0.999 && cpu_token == cuda_token &&
        cpu_context->token_count() == embeddings.token_count &&
        cuda_context->position() == embeddings.token_count;
    float decode_maximum_error = 0.0F;
    double decode_cosine = 1.0;
    std::ptrdiff_t cpu_decode_token = -1;
    std::ptrdiff_t cuda_decode_token = -1;
    chapter01::TokenSequence runtime_cpu_tokens;
    chapter01::TokenSequence runtime_cuda_tokens;
    std::string runtime_generated_text;
    std::size_t runtime_cpu_position = 0;
    std::size_t runtime_cuda_position = 0;
    bool service_sync_match = false;
    bool service_stream_match = false;
    bool service_metrics_match = false;
    std::size_t service_factory_calls = 0;
    bool service_batch_match = false;
    bool service_rejections_match = false;
    bool service_batch_released = false;
    std::size_t service_model_batch_calls = 0;
    std::size_t service_tensor_batch_requests = 0;
    std::size_t service_prefill_group_calls = 0;
    std::size_t service_prefill_group_requests = 0;
    std::size_t service_batch_workspaces = 0;
    std::size_t service_vision_batch_calls = 0;
    std::size_t service_vision_max_batch_size = 0;
    std::size_t service_async_prefill_group_calls = 0;
    std::size_t service_async_tensor_batch_requests = 0;
    std::size_t service_async_packed_prefill_calls = 0;
    std::size_t service_packed_prefill_calls = 0;
    std::size_t service_prefill_workspaces = 0;
    std::size_t service_timed_prefill_calls = 0;
    std::size_t service_timed_prefill_requests = 0;
    std::size_t service_timed_decode_calls = 0;
    std::size_t service_timed_decode_requests = 0;
    double service_request_parse_image_decode_ms = 0.0;
    double service_preprocess_ms = 0.0;
    double service_vision_ms = 0.0;
    double service_embedding_composition_ms = 0.0;
    double service_language_prefill_ms = 0.0;
    double service_language_decode_ms = 0.0;
    double service_end_to_end_ms = 0.0;
    double service_serial_prefill_ms = 0.0;
    double service_batched_prefill_ms = 0.0;
    if (mixed_prompt && matched) {
        std::vector<float> cpu_decode_logits;
        std::vector<float> cuda_decode_logits;
        const auto cpu_decode_status = cpu_context->decode_token(
            static_cast<std::int32_t>(cpu_token), &cpu_decode_logits);
        const auto cuda_decode_status = cuda_context->forward_token(
            static_cast<std::int32_t>(cuda_token), &cuda_decode_logits);
        if (!cpu_decode_status.is_ok() || !cuda_decode_status.is_ok() ||
            cpu_decode_logits.size() != cuda_decode_logits.size()) {
            std::cerr << "SmolVLM mixed decode failed: "
                      << (cpu_decode_status.is_ok()
                              ? cuda_decode_status.message()
                              : cpu_decode_status.message())
                      << '\n';
            return 1;
        }
        double decode_dot = 0.0;
        double cpu_decode_square = 0.0;
        double cuda_decode_square = 0.0;
        for (std::size_t value = 0; value < cpu_decode_logits.size(); ++value) {
            decode_maximum_error = std::max(
                decode_maximum_error,
                std::fabs(cpu_decode_logits[value] - cuda_decode_logits[value]));
            decode_dot += static_cast<double>(cpu_decode_logits[value]) *
                cuda_decode_logits[value];
            cpu_decode_square += static_cast<double>(cpu_decode_logits[value]) *
                cpu_decode_logits[value];
            cuda_decode_square += static_cast<double>(cuda_decode_logits[value]) *
                cuda_decode_logits[value];
        }
        decode_cosine = decode_dot /
            std::sqrt(cpu_decode_square * cuda_decode_square);
        cpu_decode_token = std::distance(
            cpu_decode_logits.begin(),
            std::max_element(cpu_decode_logits.begin(), cpu_decode_logits.end()));
        cuda_decode_token = std::distance(
            cuda_decode_logits.begin(),
            std::max_element(cuda_decode_logits.begin(), cuda_decode_logits.end()));
        matched = matched && std::isfinite(decode_maximum_error) &&
            std::isfinite(decode_cosine) && decode_cosine >= 0.999 &&
            cpu_decode_token == cuda_decode_token &&
            cpu_context->token_count() == embeddings.token_count + 1 &&
            cuda_context->position() == embeddings.token_count + 1;
#ifdef CPP_LLM_MULTIMODAL_HAS_REAL_TOKENIZER
        auto cpu_runtime_context = cpu_model->create_context();
        auto cuda_runtime_context = create_language_context(
            embeddings.token_count + generation_tokens, &error);
        auto cpu_executor = cpp_llm_engine::EmbeddingRequestExecutor::create(
            std::move(cpu_runtime_context), embeddings, &error);
        auto cuda_executor = cpp_llm_engine::EmbeddingRequestExecutor::create(
            std::move(cuda_runtime_context), embeddings, &error);
        if (cpu_executor == nullptr || cuda_executor == nullptr) {
            std::cerr << "SmolVLM Runtime executor creation failed: "
                      << error << '\n';
            return 1;
        }
        chapter06_generation::GenerationConfig generation;
        generation.max_new_tokens = generation_tokens;
        generation.max_context_tokens = embeddings.token_count + generation_tokens;
        generation.eos_token_id = cuda_model->eos_token_id();
        chapter06_generation::Runtime runtime(generation);
        chapter06_generation::GreedySampler sampler;
        const chapter06_generation::TokenSequence positions(
            embeddings.token_count, 0);
        chapter06_generation::Request cpu_request(positions);
        chapter06_generation::Request cuda_request(positions);
        const std::size_t cpu_steps = runtime.generate(
            cpu_request, sampler, *cpu_executor);
        const std::size_t cuda_steps = runtime.generate(
            cuda_request, sampler, *cuda_executor);
        runtime_cpu_tokens.assign(
            cpu_request.generated().begin(), cpu_request.generated().end());
        runtime_cuda_tokens.assign(
            cuda_request.generated().begin(), cuda_request.generated().end());
        runtime_cpu_position = cpu_executor->context_token_count();
        runtime_cuda_position = cuda_executor->context_token_count();
        runtime_generated_text = tokenizer->decode(
            runtime_cuda_tokens, false, true);
        const auto generated_count = runtime_cpu_tokens.size();
        const auto decode_count = generated_count == 0 ? 0 : generated_count - 1;
        matched = matched && generated_count > 0 && generated_count <= generation_tokens &&
            cpu_steps == generated_count && cuda_steps == generated_count &&
            cpu_request.finished() && cuda_request.finished() &&
            runtime_cpu_tokens == runtime_cuda_tokens &&
            runtime_cpu_position == embeddings.token_count + decode_count &&
            runtime_cuda_position == embeddings.token_count + decode_count;
#ifdef CPP_LLM_MULTIMODAL_HAS_SERVICE
        if (service_mode && matched) {
            const bool http_mixed = alternate_seen || alternate_image_seen;
            std::vector<SmolvlmHttpReference> http_references{{runtime_cpu_tokens, embeddings.token_count}};
            multimodal::RgbImage alternate_image;
            const auto visual_begin = embeddings.values.begin() + prompt_prefix_tokens * embeddings.hidden_size;
            std::vector<std::vector<float>> image_visual_references{
                std::vector<float>(visual_begin, visual_begin + visual_tokens * embeddings.hidden_size)};
            if (alternate_image_seen) {
                multimodal::PreprocessedImage alternate_prepared;
                if (!multimodal::load_rgb_image(alternate_image_path, &alternate_image, &error) ||
                    (alternate_image.width == image.width && alternate_image.height == image.height &&
                     alternate_image.pixels == image.pixels) ||
                    !multimodal::preprocess_image(alternate_image, preprocess, &alternate_prepared, &error) ||
                    alternate_prepared.patches.patch_count != selected.patch_count ||
                    alternate_prepared.patches.patch_values != selected.patch_values) {
                    std::cerr << "alternate image requires distinct pixels and the same preprocessed grid: " << error << '\n';
                    return 1;
                }
                std::vector<std::size_t> alternate_positions(source_grid * source_grid);
                for (std::size_t position = 0; position < alternate_positions.size(); ++position) {
                    alternate_positions[position] = position;
                }
                status = pipeline.forward(&vision_context, alternate_prepared.patches, alternate_positions,
                    source_grid, source_grid, &visual_output);
                std::vector<float> alternate_visual(image_visual_references[0].size());
                if (status.is_ok()) status = vision_context.download(visual_output,
                    alternate_visual.data(), alternate_visual.size() * sizeof(float));
                if (status.is_ok()) status = vision_context.synchronize();
                if (status.is_ok() && vision_attention_path != "three-stage") {
                    vision_context.set_vision_attention_path(
                        cpp_llm_engine::cuda::CudaVisionAttentionPath::ThreeStage);
                    status = pipeline.forward(&vision_context, alternate_prepared.patches, alternate_positions,
                        source_grid, source_grid, &visual_output);
                    std::vector<float> baseline_visual(alternate_visual.size());
                    if (status.is_ok()) status = vision_context.download(visual_output,
                        baseline_visual.data(), baseline_visual.size() * sizeof(float));
                    if (status.is_ok()) status = vision_context.synchronize();
                    vision_context.set_vision_attention_path(vision_attention_kernel_path);
                    if (status.is_ok() && !smolvlm_visual_matches(alternate_visual.data(),
                            baseline_visual.data(), alternate_visual.size())) {
                        std::cerr << "alternate image vision candidate differs from three-stage baseline\n";
                        return 1;
                    }
                }
                SmolvlmHttpReference reference;
                if (!status.is_ok() || !make_smolvlm_http_reference(*cpu_model, *tokenizer, question,
                        alternate_visual, visual_tokens, embeddings.hidden_size, generation, &reference, &error) ||
                    reference.positions != embeddings.token_count || reference.tokens == runtime_cpu_tokens ||
                    reference.tokens.size() != runtime_cpu_tokens.size()) {
                    std::cerr << "image reference requires equal lengths/counts and distinct tokens: "
                              << error << ' ' << status.message() << '\n';
                    return 1;
                }
                image_visual_references.push_back(std::move(alternate_visual));
                if (smolvlm_visual_matches(image_visual_references[0].data(),
                        image_visual_references[1].data(), image_visual_references[0].size())) {
                    std::cerr << "image references must distinguish swapped visual outputs\n";
                    return 1;
                }
                http_references.push_back(std::move(reference));
            }
            if (alternate_seen) {
                const auto begin = embeddings.values.begin() + prompt_prefix_tokens * embeddings.hidden_size;
                const std::vector<float> visual(begin, begin + visual_tokens * embeddings.hidden_size);
                SmolvlmHttpReference reference;
                if (!make_smolvlm_http_reference(*cpu_model, *tokenizer, alternate_question,
                        visual, visual_tokens, embeddings.hidden_size, generation, &reference, &error) ||
                    reference.positions == embeddings.token_count || reference.tokens == runtime_cpu_tokens ||
                    reference.tokens.size() != runtime_cpu_tokens.size()) {
                    std::cerr << "alternate reference requires distinct lengths/tokens and equal generation counts: " << error << '\n';
                    return 1;
                }
                http_references.push_back(std::move(reference));
            }
            const auto full_http_references = http_references;
            auto service_generation = generation;
            if (http_stop_seen) {
                service_generation.eos_token_id = http_stop_token;
                for (std::size_t variant = 0; variant < 2; ++variant) {
                    if (!make_smolvlm_http_reference(*cpu_model, *tokenizer, question,
                            image_visual_references[variant], visual_tokens, embeddings.hidden_size,
                            service_generation, &http_references[variant], &error)) {
                        std::cerr << "HTTP stopping reference failed: " << error << '\n';
                        return 1;
                    }
                }
                const auto first = http_references[0].tokens.size(), second = http_references[1].tokens.size();
                if (std::min(first, second) < 2 || first == second || std::max(first, second) != generation_tokens) {
                    std::cerr << "HTTP stopping workload requires distinct lengths, paired decode and one full-length reference\n";
                    return 1;
                }
                if (http_refill && std::max(first, second) < 2 * std::min(first, second) + 2) {
                    std::cerr << "HTTP refill reference does not leave a complete overlap window\n";
                    return 1;
                }
                std::cout << "http_stop_policy: test-configured-token token=" << http_stop_token
                          << " output_lengths=" << first << ',' << second
                          << " model_eos=" << cuda_model->eos_token_id() << std::endl;
            }
            if (http_mixed) {
                std::cout << "http_reference_lengths: " << http_references[0].positions << ','
                          << http_references[1].positions << '\n';
                for (std::size_t index = 0; index < http_references.size(); ++index) {
                    std::cout << "http_reference_tokens: variant=" << index << ' '
                              << token_array_json(http_references[index].tokens) << '\n';
                }
            }
            for (const auto& reference : http_references) service_generation.max_context_tokens =
                std::max(service_generation.max_context_tokens, reference.positions + generation_tokens);
            chapter06_generation::Runtime service_runtime(service_generation);
            std::vector<std::shared_ptr<SmolvlmHttpObservation>> http_observations;
            auto http_release_sequence = std::make_shared<SmolvlmHttpReleaseSequence>();
            std::size_t http_warm_bytes = 0, http_warm_tables = 0;
            cpp_llm_engine::CudaEmbeddingBatchRunner service_runner(
                *cuda_model,
                cpp_llm_engine::CudaEmbeddingPrefillPath::PackedEqualLength,
                language_kernel_path);
            CudaHttpRefillGate refill_gate(service_runner);
            chapter10_serving::ServiceCore service(
                service_batch_size, service_batch_size, {}, {}, {}, &refill_gate);
            chapter10_serving::AsyncServiceLoop async_service(
                service, service_runtime, sampler, 2048, 0,
                std::chrono::milliseconds(10));
            std::vector<std::weak_ptr<chapter06_generation::RequestModelExecutor>>
                service_executors;
            chapter10_serving::CompletionRequestCollector preparation_collector(
                [&](const std::vector<chapter10_serving::HttpRequest>& requests,
                    std::vector<chapter10_serving::CompletionPreparationResult>* results) {
                    service_factory_calls += requests.size();
                    results->assign(requests.size(), {});
                    std::vector<multimodal::MultimodalHttpRequest> parsed(
                        requests.size());
                    std::vector<multimodal::PreprocessedImage> prepared_images(
                        requests.size());
                    std::vector<std::size_t> valid_indices;
                    std::vector<multimodal::PatchTensor> patch_batch;
                    std::vector<std::vector<std::size_t>> position_batch;
                    for (std::size_t index = 0; index < requests.size(); ++index) {
                        std::string request_error;
                        auto stage_started = std::chrono::steady_clock::now();
                        const bool parsed_request =
                            multimodal::parse_multimodal_http_request(
                                requests[index].body, &parsed[index], &request_error);
                        service_request_parse_image_decode_ms +=
                            std::chrono::duration<double,
                            std::milli>(std::chrono::steady_clock::now() -
                                       stage_started).count();
                        stage_started = std::chrono::steady_clock::now();
                        const bool preprocessed = parsed_request &&
                            multimodal::preprocess_image(
                                parsed[index].image, preprocess,
                                &prepared_images[index], &request_error);
                        service_preprocess_ms += std::chrono::duration<double,
                            std::milli>(std::chrono::steady_clock::now() -
                                       stage_started).count();
                        if (!preprocessed) {
                            (*results)[index].status =
                                chapter10_serving::CompletionPrepareStatus::invalid_request;
                            (*results)[index].error = std::move(request_error);
                            continue;
                        }
                        std::vector<std::size_t> request_positions(
                            prepared_images[index].patches.patch_count);
                        for (std::size_t position = 0;
                             position < request_positions.size(); ++position) {
                            request_positions[position] = position;
                        }
                        valid_indices.push_back(index);
                        patch_batch.push_back(prepared_images[index].patches);
                        position_batch.push_back(std::move(request_positions));
                    }
                    if (valid_indices.empty()) return;

                    const auto vision_started = std::chrono::steady_clock::now();
                    CudaTensor request_visual_output;
                    auto request_status = CudaTensor::create_contiguous(
                        {valid_indices.size() * visual_tokens, config.projection_dim},
                        DType::Float32,
                        &request_visual_output);
                    if (request_status.is_ok()) {
                        request_status = pipeline.forward_batch(
                            &vision_context, patch_batch, position_batch,
                            source_grid, source_grid, &request_visual_output);
                    }
                    std::vector<float> packed_visual_values(
                        valid_indices.size() * visual_tokens * config.projection_dim);
                    if (request_status.is_ok()) {
                        request_status = vision_context.download(
                            request_visual_output,
                            packed_visual_values.data(),
                            packed_visual_values.size() * sizeof(float));
                    }
                    if (request_status.is_ok()) {
                        request_status = vision_context.synchronize();
                    }
                    service_vision_ms += std::chrono::duration<double, std::milli>(
                        std::chrono::steady_clock::now() - vision_started).count();
                    if (!request_status.is_ok()) {
                        for (const std::size_t index : valid_indices) {
                            (*results)[index].status =
                                chapter10_serving::CompletionPrepareStatus::executor_unavailable;
                            (*results)[index].error = request_status.message();
                        }
                        return;
                    }

                    const auto composition_started = std::chrono::steady_clock::now();
                    const std::size_t values_per_image =
                        visual_tokens * config.projection_dim;
                    for (std::size_t slot = 0; slot < valid_indices.size(); ++slot) {
                        const std::size_t index = valid_indices[slot];
                        auto& result = (*results)[index];
                        std::string create_error;
                        multimodal::SmolvlmPromptChunks request_prompt;
                        if (!multimodal::build_smolvlm_single_turn_prompt(
                                parsed[index].prompt, 0, 0,
                                &request_prompt, &create_error)) {
                            result.status = chapter10_serving::
                                CompletionPrepareStatus::invalid_request;
                            result.error = std::move(create_error);
                            continue;
                        }
                        chapter01::TokenSequence request_tokens;
                        std::size_t placeholder =
                            std::numeric_limits<std::size_t>::max();
                        for (const auto& chunk : request_prompt.chunks) {
                            if (chunk.kind == multimodal::PromptChunkKind::Text) {
                                const auto chunk_tokens = tokenizer->encode(
                                    chunk.text, false, true);
                                request_tokens.insert(
                                    request_tokens.end(), chunk_tokens.begin(),
                                    chunk_tokens.end());
                            } else if (placeholder ==
                                       std::numeric_limits<std::size_t>::max()) {
                                placeholder = request_tokens.size();
                                request_tokens.push_back(0);
                            } else {
                                create_error =
                                    "service request contains multiple image placeholders";
                                break;
                            }
                        }
                        cpp_llm_engine::core::DecoderEmbeddingSequence request_text;
                        if (!create_error.empty() ||
                            placeholder == std::numeric_limits<std::size_t>::max() ||
                            !cpu_model->embed_tokens(
                                request_tokens, &request_text, &create_error)) {
                            result.status = chapter10_serving::
                                CompletionPrepareStatus::executor_unavailable;
                            result.error = std::move(create_error);
                            continue;
                        }
                        std::vector<float> request_visual_values(
                            packed_visual_values.begin() + slot * values_per_image,
                            packed_visual_values.begin() + (slot + 1) * values_per_image);
                        multimodal::MultimodalEmbeddingSequence request_sequence;
                        if (!multimodal::compose_multimodal_embeddings(
                                {request_text.token_count, request_text.hidden_size,
                                 std::move(request_text.values)},
                                {{placeholder,
                                  {visual_tokens, config.projection_dim,
                                   std::move(request_visual_values)}}},
                                &request_sequence, &create_error)) {
                            result.status = chapter10_serving::
                                CompletionPrepareStatus::executor_unavailable;
                            result.error = std::move(create_error);
                            continue;
                        }
                        cpp_llm_engine::core::DecoderEmbeddingSequence request_embeddings{
                            request_sequence.embeddings.rows,
                            request_sequence.embeddings.cols,
                            std::move(request_sequence.embeddings.values)};
                        auto context = create_language_context(
                            request_embeddings.token_count + generation_tokens, &create_error);
                        std::shared_ptr<SmolvlmHttpObservation> observation;
                        if (http_mixed && context != nullptr) {
                            const auto& request_image = parsed[index].image;
                            const bool first_image = request_image.width == image.width &&
                                request_image.height == image.height && request_image.pixels == image.pixels;
                            const bool second_image = request_image.width == alternate_image.width &&
                                request_image.height == alternate_image.height && request_image.pixels == alternate_image.pixels;
                            const auto variant = alternate_image_seen ? (first_image ? 0U : 1U) :
                                (parsed[index].prompt == question ? 0U : 1U);
                            bool visual_match = true;
                            if (alternate_image_seen) {
                                const auto& expected_visual = image_visual_references[variant];
                                visual_match = smolvlm_visual_matches(
                                    packed_visual_values.data() + slot * values_per_image,
                                    expected_visual.data(), values_per_image);
                            }
                            if ((alternate_image_seen && ((!first_image && !second_image) ||
                                  parsed[index].prompt != question || !visual_match)) ||
                                (!alternate_image_seen && variant == 1 && parsed[index].prompt != alternate_question) ||
                                request_embeddings.token_count != http_references[variant].positions ||
                                context->capacity_tokens() != request_embeddings.token_count + generation_tokens) {
                                result.status = chapter10_serving::CompletionPrepareStatus::executor_unavailable;
                                result.error = "HTTP image, visual output, question, length, or capacity does not match reference";
                                continue;
                            }
                            observation = std::make_shared<SmolvlmHttpObservation>();
                            observation->variant = variant;
                            observation->positions = request_embeddings.token_count;
                            observation->capacity = context->capacity_tokens();
                            observation->release_sequence = http_release_sequence;
                        }
                        result.prepared.executor =
                            cpp_llm_engine::EmbeddingRequestExecutor::create(
                                std::move(context), request_embeddings, &create_error);
                        if (result.prepared.executor == nullptr) {
                            result.status = chapter10_serving::
                                CompletionPrepareStatus::executor_unavailable;
                            result.error = std::move(create_error);
                            continue;
                        }
                        if (observation) {
                            auto executor = std::dynamic_pointer_cast<cpp_llm_engine::EmbeddingRequestExecutor>(
                                result.prepared.executor);
                            result.prepared.executor = observe_smolvlm_http_executor(std::move(executor), observation);
                            http_observations.push_back(std::move(observation));
                        }
                        result.prepared.prompt_positions.assign(
                            request_embeddings.token_count, 0);
                        service_executors.push_back(result.prepared.executor);
                        result.status =
                            chapter10_serving::CompletionPrepareStatus::ready;
                    }
                    service_embedding_composition_ms +=
                        std::chrono::duration<double, std::milli>(
                            std::chrono::steady_clock::now() -
                            composition_started).count();
                },
                service_batch_size,
                std::chrono::milliseconds(10));
            chapter10_serving::HttpAdapter adapter(
                service, service_runtime, sampler, {}, {}, {},
                &async_service, &preparation_collector);
            // 同一模型、服务与工作区处理多轮请求；每轮只重建请求对象。
            for (std::size_t service_round = 1; service_round <= service_rounds; ++service_round) {
                const auto round_requests = service_batch_size + (http_refill ? 1U : 0U);
                const std::size_t short_variant = http_stop_seen && http_references[1].tokens.size() <
                    http_references[0].tokens.size() ? 1 : 0;
                const auto variant_at = [&](std::size_t index) {
                    return http_refill && index == 2 ? short_variant :
                        (http_mixed ? (index + service_round - 1) % 2 : 0);
                };
                const auto request_id_at = [&](std::size_t index) {
                    return 901 + (service_round - 1) * round_requests + index;
                };
                std::vector<chapter10_serving::HttpResponse> responses(
                    round_requests);
                std::vector<std::string> request_bodies;
                request_bodies.reserve(round_requests);
                for (std::size_t index = 0; index < round_requests; ++index) {
                    request_bodies.push_back(service_request_body(
                        request_id_at(index),
                        alternate_image_seen && variant_at(index) == 1 ? alternate_image : image,
                        alternate_seen && variant_at(index) == 1 ? alternate_question : question));
                }
                if (http_refill) {
                    const auto short_index = variant_at(0) == short_variant ? 0U : 1U;
                    refill_gate.arm(request_id_at(short_index), request_id_at(1 - short_index), request_id_at(2));
                }
                chapter10_serving::HttpResponse stream_response;
                RecordingWriter writer;
                const std::size_t stream_request_index =
                    service_batch_size == 1
                        ? (service_round % 2 == 1 ? 0 : service_batch_size) : 1;
                std::vector<std::thread> clients;
                clients.reserve(round_requests);
                cudaProfilerStart();
                const auto service_started = std::chrono::steady_clock::now();
                for (std::size_t index = 0; index < service_batch_size; ++index) {
                    if (index == stream_request_index) {
                        clients.emplace_back([&, index] {
                            stream_response = adapter.handle_stream({
                                "POST", "/v1/completions", request_bodies[index]}, writer);
                        });
                    } else {
                        clients.emplace_back([&, index] {
                            responses[index] = adapter.handle({
                                "POST", "/v1/completions", request_bodies[index]});
                        });
                    }
                }
                bool refill_queued = !http_refill;
                std::size_t paused_long_position = 0;
                if (http_refill) {
                    const bool paused = refill_gate.wait_paused();
                    bool isolated = paused;
                    const auto offset = (service_round - 1) * round_requests;
                    for (std::size_t index = offset; paused && index < offset + 2; ++index) {
                        const auto& observation = http_observations.at(index);
                        if (observation->variant == short_variant) {
                            isolated = isolated && observation->released && service_executors.at(index).expired();
                        } else {
                            const auto executor = std::dynamic_pointer_cast<cpp_llm_engine::EmbeddingRequestExecutor>(
                                service_executors.at(index).lock());
                            paused_long_position = executor ? executor->context_token_count() : 0;
                            isolated = isolated && !observation->released && executor &&
                                paused_long_position == observation->positions + http_references[short_variant].tokens.size();
                        }
                    }
                    std::atomic<bool> refill_finished{false};
                    if (isolated) {
                        clients.emplace_back([&] {
                            responses[2] = adapter.handle({"POST", "/v1/completions", request_bodies[2]});
                            refill_finished = true;
                        });
                        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(30);
                        while (!refill_finished && std::chrono::steady_clock::now() < deadline) {
                            if (async_service.snapshot().queued_submissions == 1) { refill_queued = true; break; }
                            std::this_thread::yield();
                        }
                    }
                    refill_gate.open();
                    // refill_finished 被第三个线程引用，必须在离开其作用域前 join。
                    for (auto& client : clients) client.join();
                    if (!isolated || !refill_queued) {
                        std::cerr << "HTTP refill handoff failed: paused=" << paused
                                  << " isolated=" << isolated << " queued=" << refill_queued
                                  << " long_position=" << paused_long_position
                                  << " refill_status=" << responses[2].status_code
                                  << " refill_response=" << responses[2].body << '\n';
                        return 1;
                    }
                } else {
                    for (auto& client : clients) client.join();
                }
                service_end_to_end_ms += std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - service_started).count();
                cudaProfilerStop();
                service_sync_match = true;
                for (std::size_t index = 0; index < round_requests; ++index) {
                    if (index == stream_request_index) continue;
                    const auto& expected_tokens = http_references[
                        variant_at(index)].tokens;
                    service_sync_match = service_sync_match &&
                        responses[index].status_code == 200 &&
                        responses[index].body.find(
                            token_array_json(expected_tokens)) != std::string::npos &&
                        responses[index].body.find("\"request_id\":" + std::to_string(
                            request_id_at(index)) + ",") != std::string::npos;
                    if (responses[index].status_code != 200 ||
                        responses[index].body.find(token_array_json(expected_tokens)) ==
                            std::string::npos) {
                        std::cerr << "SmolVLM completion verification failed: round="
                                  << service_round << " index=" << index
                                  << " status=" << responses[index].status_code
                                  << " response=" << responses[index].body << '\n';
                    }
                }
                service_stream_match = stream_request_index == service_batch_size ||
                    (stream_response.status_code == 200 &&
                    writer.headers_written && writer.finished &&
                    writer.head.status_code == 200 &&
                    writer.head.content_type == "text/event-stream" &&
                    (http_mixed ? smolvlm_http_sse_matches(writer.body, http_references[
                        (stream_request_index + service_round - 1) % 2].tokens) :
                        contains_tokens_in_order(writer.body, runtime_cuda_tokens)) &&
                    writer.body.find("\"finish_reason\":\"stop\"") !=
                        std::string::npos);
                const auto service_snapshot = async_service.snapshot();
                if (service_snapshot.last_failure) {
                    std::cerr << "SmolVLM service request failed: request_id="
                              << service_snapshot.last_failure->request_id
                              << " reason=" << service_snapshot.last_failure->reason << '\n';
                }
                if (!service_stream_match) {
                    std::cerr << "SmolVLM SSE verification failed: status="
                              << stream_response.status_code << " response="
                              << stream_response.body << " events=" << writer.body << '\n';
                }
                const auto& metrics = service_snapshot.metrics;
                const auto collector_stats = preparation_collector.stats();
                service_vision_batch_calls = collector_stats.batch_calls;
                service_vision_max_batch_size = collector_stats.max_batch_size;
                service_async_prefill_group_calls =
                    service_snapshot.dispatch.prefill_group_calls;
                service_async_tensor_batch_requests =
                    service_snapshot.dispatch.tensor_batch_requests;
                service_async_packed_prefill_calls =
                    service_runner.packed_prefill_count();
                const auto service_timing = service_runner.timing();
                service_timed_prefill_calls = service_timing.prefill_calls;
                service_timed_prefill_requests = service_timing.prefill_requests;
                service_timed_decode_calls = service_timing.decode_calls;
                service_timed_decode_requests = service_timing.decode_requests;
                service_language_prefill_ms = service_timing.prefill_seconds * 1000.0;
                service_language_decode_ms = service_timing.decode_seconds * 1000.0;
                const auto completed_requests = service_round * round_requests;
                std::size_t generated_per_round = 0, max_generated = 0;
                for (std::size_t index = 0; index < round_requests; ++index) {
                    const auto count = http_references[variant_at(index)].tokens.size();
                    generated_per_round += count;
                    max_generated = std::max(max_generated, count);
                }
                const auto decode_requests_per_round = generated_per_round - round_requests;
                const auto decode_calls_per_round = max_generated - 1;
                const bool executors_released = service_executors.size() == completed_requests &&
                    std::all_of(service_executors.begin(), service_executors.end(),
                        [](const auto& executor) { return executor.expired(); });
                service_metrics_match = service_factory_calls == completed_requests &&
                    service_vision_batch_calls == service_round * (http_refill ? 2 : 1) &&
                    service_vision_max_batch_size == service_batch_size &&
                    service_async_prefill_group_calls == service_round * (http_refill ? 2 : 1) &&
                    service_async_packed_prefill_calls ==
                        (service_batch_size > 1 && !alternate_seen ? service_round : 0U) &&
                    service_async_tensor_batch_requests == decode_requests_per_round * service_round &&
                    service_timed_prefill_calls == service_round * (http_refill ? 2 : 1) &&
                    service_timed_prefill_requests == completed_requests &&
                    service_timed_decode_calls == decode_calls_per_round * service_round &&
                    service_timed_decode_requests == decode_requests_per_round * service_round &&
                    metrics.accepted_total == completed_requests &&
                    metrics.completed_total == completed_requests &&
                    metrics.released_total == completed_requests &&
                    metrics.generated_tokens_total == generated_per_round * service_round &&
                    metrics.failed_total == 0 && metrics.cancelled_total == 0 &&
                    metrics.timed_out_total == 0 && metrics.queue_full_total == 0 &&
                    metrics.duplicate_total == 0 && metrics.invalid_total == 0 &&
                    executors_released && !service_snapshot.last_failure &&
                    service_runner.workspace_count() == (http_stop_seen ? 2U : (decode_count > 0 ? 1U : 0U)) &&
                    service_runner.prefill_workspace_count() == (service_batch_size > 1 && !alternate_seen ? 1U : 0U) &&
                    service_snapshot.waiting == 0 && service_snapshot.running == 0 &&
                    service_snapshot.queued_submissions == 0 &&
                    (!http_refill || (refill_queued && refill_gate.refill_pairs() > 0));
                if (http_mixed) {
                    bool positions_match = http_observations.size() == completed_requests;
                    for (const auto& observation : http_observations) {
                        positions_match = positions_match && observation->released &&
                            observation->final_position == observation->positions +
                                http_references[observation->variant].tokens.size() - 1;
                    }
                    bool release_order_match = true;
                    if (http_stop_seen) {
                        const auto offset = (service_round - 1) * round_requests;
                        const auto& first = http_observations.at(offset);
                        const auto& second = http_observations.at(offset + 1);
                        const bool first_is_short = http_references[first->variant].tokens.size() <
                            http_references[second->variant].tokens.size();
                        release_order_match = first->variant != second->variant &&
                            first->release_order > 0 && second->release_order > 0 &&
                            (first_is_short ? first->release_order < second->release_order :
                                second->release_order < first->release_order);
                    }
                    const auto bytes = service_runner.workspace_reported_bytes();
                    const auto tables = service_runner.row_pointer_table_count();
                    if (service_round == 2) { http_warm_bytes = bytes; http_warm_tables = tables; }
                    const bool cache_match = service_round <= 2 ||
                        (bytes == http_warm_bytes && tables == http_warm_tables);
                    service_metrics_match = service_metrics_match && positions_match && cache_match && release_order_match;
                    std::cout << "http_mixed_round: " << service_round << '/' << service_rounds
                              << " input_kind=" << (alternate_image_seen ? "images" : "questions")
                              << " sync_variant=" << ((service_round - 1) % 2)
                              << " sse_variant=" << (service_round % 2)
                              << " positions_match=" << (positions_match ? "true" : "false")
                              << " cache_match=" << (cache_match ? "true" : "false")
                              << " release_order_match=" << (release_order_match ? "true" : "false")
                              << " reported_workspace_bytes=" << bytes << " row_pointer_tables=" << tables
                              << " accepted=" << metrics.accepted_total << " released=" << metrics.released_total << std::endl;
                    if (http_stop_seen) {
                        const auto singleton_steps = 2 * service_timed_decode_calls - service_timed_decode_requests;
                        std::cout << "http_stop_round: " << service_round << '/' << service_rounds
                                  << " singleton_decode_steps=" << singleton_steps
                                  << " generated=" << metrics.generated_tokens_total
                                  << " decode_calls=" << service_timed_decode_calls
                                  << " decode_requests=" << service_timed_decode_requests
                                  << " status=" << (service_sync_match && service_stream_match && service_metrics_match ? "PASS" : "FAIL")
                                  << std::endl;
                    }
                    if (http_refill) {
                        std::cout << "http_refill_round: " << service_round << '/' << service_rounds
                                  << " queued_before_resume=" << (refill_queued ? "true" : "false")
                                  << " paused_long_position=" << paused_long_position
                                  << " refill_pair_steps=" << refill_gate.refill_pairs()
                                  << " prefill_requests=" << service_timed_prefill_requests
                                  << " vision_batches=" << service_vision_batch_calls
                                  << " generated=" << metrics.generated_tokens_total
                                  << " status=" << (service_sync_match && service_stream_match && service_metrics_match ? "PASS" : "FAIL")
                                  << std::endl;
                    }
                }
                if (service_rounds > 1) {
                    std::cout << "service_round: " << service_round << '/' << service_rounds
                              << " batch=" << service_batch_size
                              << " accepted=" << metrics.accepted_total
                              << " completed=" << metrics.completed_total
                              << " released=" << metrics.released_total
                              << " decode_workspaces=" << service_runner.workspace_count()
                              << " prefill_workspaces=" << service_runner.prefill_workspace_count()
                              << " executors_released=" << (executors_released ? "true" : "false")
                              << " sse_requests=" << (stream_request_index < service_batch_size ? 1 : 0)
                              << " status=" << (service_sync_match && service_stream_match &&
                                  service_metrics_match ? "PASS" : "FAIL") << std::endl;
                }
                if (!service_sync_match || !service_stream_match || !service_metrics_match) {
                    std::cerr << "SmolVLM shared service failed at round " << service_round
                              << " batch=" << service_batch_size << '\n';
                    return 1;
                }
            }
            auto serial_executor_a = cpp_llm_engine::EmbeddingRequestExecutor::create(
                create_language_context(embeddings.token_count + generation_tokens, &error),
                embeddings,
                &error);
            auto serial_executor_b = cpp_llm_engine::EmbeddingRequestExecutor::create(
                create_language_context(embeddings.token_count + generation_tokens, &error),
                embeddings,
                &error);
            chapter06_generation::Request serial_request_a(positions);
            chapter06_generation::Request serial_request_b(positions);
            chapter10_serving::ServiceCore serial_service(2, 2);
            const bool serial_admitted = serial_executor_a != nullptr &&
                serial_executor_b != nullptr &&
                serial_service.admit(
                    905, serial_request_a, sampler, serial_executor_a).accepted() &&
                serial_service.admit(
                    906, serial_request_b, sampler, serial_executor_b).accepted();
            if (!serial_admitted) {
                std::cerr << "SmolVLM serial context/admission failed: " << error << '\n';
            }
            const auto serial_start = std::chrono::steady_clock::now();
            const auto serial_prefill_stats = serial_service.dispatch_step(runtime, 2048);
            const auto serial_end = std::chrono::steady_clock::now();
            service_serial_prefill_ms = std::chrono::duration<double, std::milli>(
                serial_end - serial_start).count();
            for (std::size_t step = 1;
                 step < generation_tokens + 2 &&
                     (!serial_request_a.terminal() || !serial_request_b.terminal());
                 ++step) {
                if (serial_service.dispatch_step(runtime, 2048).scheduled_requests == 0) {
                    break;
                }
            }
            const bool serial_released =
                serial_service.release_terminal() == 2 &&
                serial_service.inflight_size() == 0;
            cpp_llm_engine::CudaEmbeddingBatchRunner batch_runner(
                *cuda_model,
                cpp_llm_engine::CudaEmbeddingPrefillPath::PackedEqualLength,
                language_kernel_path);
            auto batch_executor_a = cpp_llm_engine::EmbeddingRequestExecutor::create(
                create_language_context(embeddings.token_count + generation_tokens, &error),
                embeddings,
                &error);
            auto batch_executor_b = cpp_llm_engine::EmbeddingRequestExecutor::create(
                create_language_context(embeddings.token_count + generation_tokens, &error),
                embeddings,
                &error);
            if (batch_executor_a == nullptr || batch_executor_b == nullptr) {
                std::cerr << "SmolVLM batch executor creation failed: " << error << '\n';
                return 1;
            }
            // 拒绝错误输入后，仍用这两个执行器完成后面的真实批执行。
            std::vector<chapter06_generation::Logits> rejected_output{{-123.0f}};
            const auto original_output = rejected_output;
            const auto original_storage = batch_executor_a->embedding_storage_bytes();
            std::string rejected_error;
            const bool duplicate_executor_rejected = !batch_runner.prefill_batch(
                {batch_executor_a, batch_executor_a}, {positions, positions},
                {903, 904}, &rejected_output, &rejected_error) &&
                rejected_error.find("request_id=904") != std::string::npos;
            const bool duplicate_id_rejected = !batch_runner.prefill_batch(
                {batch_executor_a, batch_executor_b}, {positions, positions},
                {903, 903}, &rejected_output, &rejected_error) &&
                rejected_error.find("request_id=903") != std::string::npos;
            const chapter06_generation::TokenSequence wrong_length(positions.size() + 1, 0);
            const bool length_rejected = !batch_runner.prefill_batch(
                {batch_executor_a, batch_executor_b}, {wrong_length, wrong_length},
                {903, 904}, &rejected_output, &rejected_error) &&
                rejected_error.find("embedding prefill request_id=903") != std::string::npos;
            const bool position_rejected = !batch_runner.decode_batch(
                {batch_executor_a}, {0}, {1}, {903}, &rejected_output, &rejected_error) &&
                rejected_error.find("request_id=903 expected_position=1 actual_position=0") !=
                    std::string::npos;
            const auto rejected_timing = batch_runner.timing();
            service_rejections_match = duplicate_executor_rejected && duplicate_id_rejected &&
                length_rejected && position_rejected && rejected_output == original_output &&
                !batch_executor_a->prefilled() && !batch_executor_b->prefilled() &&
                batch_executor_a->context_token_count() == 0 &&
                batch_executor_b->context_token_count() == 0 &&
                batch_executor_a->embedding_storage_bytes() == original_storage &&
                batch_executor_b->embedding_storage_bytes() == original_storage &&
                batch_runner.workspace_count() == 0 &&
                batch_runner.prefill_workspace_count() == 0 &&
                rejected_timing.prefill_calls == 0 && rejected_timing.decode_calls == 0;
            if (!service_rejections_match) {
                std::cerr << "SmolVLM CUDA batch rejection checks failed: "
                          << duplicate_executor_rejected << ',' << duplicate_id_rejected << ','
                          << length_rejected << ',' << position_rejected << '\n';
                return 1;
            }
            chapter06_generation::Request batch_request_a(positions);
            chapter06_generation::Request batch_request_b(positions);
            chapter10_serving::ServiceCore batch_service(
                2, 2, {}, {}, {}, &batch_runner);
            const bool batch_admitted = batch_executor_a != nullptr &&
                batch_executor_b != nullptr &&
                batch_service.admit(
                    903, batch_request_a, sampler, batch_executor_a).accepted() &&
                batch_service.admit(
                    904, batch_request_b, sampler, batch_executor_b).accepted();
            const auto batch_start = std::chrono::steady_clock::now();
            const auto batch_prefill_stats = batch_service.dispatch_step(runtime, 2048);
            const auto batch_end = std::chrono::steady_clock::now();
            service_batched_prefill_ms = std::chrono::duration<double, std::milli>(
                batch_end - batch_start).count();
            service_model_batch_calls += batch_prefill_stats.model_batch_calls;
            service_tensor_batch_requests +=
                batch_prefill_stats.tensor_batch_requests;
            service_prefill_group_calls += batch_prefill_stats.prefill_group_calls;
            service_prefill_group_requests +=
                batch_prefill_stats.prefill_group_requests;
            const auto position_before_rejection = batch_executor_a->context_token_count();
            const bool aligned_position_rejected = batch_executor_a->prefilled() &&
                !batch_runner.decode_batch(
                    {batch_executor_a}, {0}, {position_before_rejection + 1}, {903},
                    &rejected_output, &rejected_error) &&
                rejected_error.find("expected_position=" +
                    std::to_string(position_before_rejection + 1) + " actual_position=" +
                    std::to_string(position_before_rejection)) != std::string::npos &&
                batch_executor_a->context_token_count() == position_before_rejection &&
                rejected_output == original_output && batch_runner.workspace_count() == 0 &&
                batch_runner.timing().decode_calls == 0;
            service_rejections_match = service_rejections_match && aligned_position_rejected;
            if (!aligned_position_rejected) {
                std::cerr << "SmolVLM prefilled position rejection failed: "
                          << rejected_error << '\n';
            }
            for (std::size_t step = 1;
                 step < generation_tokens + 2 &&
                     (!batch_request_a.terminal() || !batch_request_b.terminal());
                 ++step) {
                const auto stats = batch_service.dispatch_step(runtime, 2048);
                service_model_batch_calls += stats.model_batch_calls;
                service_tensor_batch_requests += stats.tensor_batch_requests;
                if (stats.scheduled_requests == 0) break;
            }
            service_batch_workspaces = batch_runner.workspace_count();
            service_packed_prefill_calls = batch_runner.packed_prefill_count();
            service_prefill_workspaces =
                batch_runner.prefill_workspace_count();
            const bool prefill_ab_match = serial_admitted && serial_released &&
                batch_admitted &&
                serial_prefill_stats.scheduled_requests == 2 &&
                serial_prefill_stats.model_batch_calls == 0 &&
                batch_prefill_stats.scheduled_requests == 2 &&
                batch_prefill_stats.prefill_group_calls == 1 &&
                batch_prefill_stats.prefill_group_requests == 2 &&
                serial_request_a.generated() == batch_request_a.generated() &&
                serial_request_b.generated() == batch_request_b.generated();
            service_batch_match = prefill_ab_match &&
                batch_request_a.finished() && batch_request_b.finished() &&
                batch_request_a.generated() == runtime_cuda_tokens &&
                batch_request_b.generated() == runtime_cuda_tokens &&
                service_model_batch_calls == decode_count &&
                service_tensor_batch_requests == 2 * decode_count &&
                service_prefill_group_calls == 1 &&
                service_prefill_group_requests == 2 &&
                service_packed_prefill_calls == 1 &&
                service_prefill_workspaces == 1 &&
                service_batch_workspaces == (decode_count > 0 ? 1U : 0U);
            service_batch_released =
                batch_service.release_terminal() == 2 &&
                batch_service.inflight_size() == 0;
            if (!service_batch_match) {
                std::cerr << "SmolVLM serial/batch verification failed: "
                          << "serial_a=" << serial_request_a.failure_reason()
                          << " serial_b=" << serial_request_b.failure_reason()
                          << " batch_a=" << batch_request_a.failure_reason()
                          << " batch_b=" << batch_request_b.failure_reason()
                          << " serial_a_tokens=" << token_array_json(serial_request_a.generated())
                          << " batch_a_tokens=" << token_array_json(batch_request_a.generated())
                          << " batch_b_tokens=" << token_array_json(batch_request_b.generated())
                          << '\n';
            }
            matched = matched && service_sync_match && service_stream_match &&
                service_metrics_match && service_batch_match && service_rejections_match &&
                service_batch_released;
            if (matched && mixed_length_rounds != 0) {
                matched = validate_mixed_cuda_embeddings(*cpu_model, *cuda_model, embeddings,
                    create_language_context, language_kernel_path, generation_tokens, mixed_length_rounds,
                    mixed_per_request_capacity);
            }
            if (matched && lifecycle_rounds != 0) {
                std::vector<cpp_llm_engine::core::DecoderEmbeddingSequence> lifecycle_inputs(2, embeddings);
                std::copy(image_visual_references[1].begin(), image_visual_references[1].end(),
                    lifecycle_inputs[1].values.begin() + prompt_prefix_tokens * embeddings.hidden_size);
                matched = validate_cuda_embedding_lifecycle(*cpu_model, *cuda_model, lifecycle_inputs,
                    {full_http_references[0].tokens, full_http_references[1].tokens}, create_language_context,
                    language_kernel_path, generation_tokens, lifecycle_rounds);
            }
        }
#else
        if (service_mode) {
            std::cerr << "mixed service requires "
                         "MULTIMODAL_ENABLE_SERVICE_INTEGRATION=ON\n";
            return 1;
        }
#endif
#endif
    }
    std::cout << std::setprecision(10)
              << "decoder_layers: " << cuda_model->layer_count() << '\n'
              << "vision_mode: "
              << (full_tile ? "full-tile" : "top-left-window") << '\n'
              << "prompt_mode: "
              << (mixed_prompt ? "mixed-text-vision" : "visual-only") << '\n'
              << "vision_gemv_path: " << vision_gemv_path << '\n'
              << "vision_attention_path: " << vision_attention_path << '\n'
              << "vision_reference_max_error: " << vision_reference_max_error << '\n'
              << "language_gemv_path: " << language_gemv_path << '\n'
              << "visual_tokens: " << visual_tokens << '\n'
              << "text_tokens: " << text_tokens << '\n'
              << "prompt_prefix_tokens: " << prompt_prefix_tokens << '\n'
              << "prompt_suffix_tokens: " << prompt_suffix_tokens << '\n'
              << "sequence_tokens: " << embeddings.token_count << '\n'
              << "hidden_size: " << config.projection_dim << '\n'
              << "logits_maximum_error: " << maximum_error << '\n'
              << "logits_cosine_similarity: " << cosine << '\n'
              << "cpu_greedy_token: " << cpu_token << '\n'
              << "cuda_greedy_token: " << cuda_token << '\n'
              << "decode_performed: "
              << (mixed_prompt ? "true" : "false") << '\n'
              << "decode_logits_maximum_error: " << decode_maximum_error << '\n'
              << "decode_logits_cosine_similarity: " << decode_cosine << '\n'
              << "cpu_decode_greedy_token: " << cpu_decode_token << '\n'
              << "cuda_decode_greedy_token: " << cuda_decode_token << '\n'
              << "runtime_generated_tokens: ";
    for (std::size_t index = 0; index < runtime_cuda_tokens.size(); ++index) {
        if (index != 0) std::cout << ',';
        std::cout << runtime_cuda_tokens[index];
    }
    std::cout << '\n'
              << "runtime_generated_text: " << runtime_generated_text << '\n'
              << "runtime_context_positions: " << runtime_cpu_position << ','
              << runtime_cuda_position << '\n'
              << "service_mode: " << (service_mode ? "true" : "false") << '\n'
              << "service_batch_size: " << service_batch_size << '\n'
              << "generation_token_limit: " << generation_tokens << '\n'
              << "service_sync_match: "
              << (service_sync_match ? "true" : "false") << '\n'
              << "service_stream_match: "
              << (service_stream_match ? "true" : "false") << '\n'
              << "service_metrics_match: "
              << (service_metrics_match ? "true" : "false") << '\n'
              << "service_factory_calls: " << service_factory_calls << '\n'
              << "service_vision_batch_calls: "
              << service_vision_batch_calls << '\n'
              << "service_vision_max_batch_size: "
              << service_vision_max_batch_size << '\n'
              << "service_async_prefill_group_calls: "
              << service_async_prefill_group_calls << '\n'
              << "service_async_tensor_batch_requests: "
              << service_async_tensor_batch_requests << '\n'
              << "service_async_packed_prefill_calls: "
              << service_async_packed_prefill_calls << '\n'
              << "service_batch_match: "
              << (service_batch_match ? "true" : "false") << '\n'
              << "service_rejections_match: "
              << (service_rejections_match ? "true" : "false") << '\n'
              << "service_batch_released: "
              << (service_batch_released ? "true" : "false") << '\n'
              << "service_model_batch_calls: "
              << service_model_batch_calls << '\n'
              << "service_tensor_batch_requests: "
              << service_tensor_batch_requests << '\n'
              << "service_prefill_group_calls: "
              << service_prefill_group_calls << '\n'
              << "service_prefill_group_requests: "
              << service_prefill_group_requests << '\n'
              << "service_batch_workspaces: "
              << service_batch_workspaces << '\n'
              << "service_packed_prefill_calls: "
              << service_packed_prefill_calls << '\n'
              << "service_prefill_workspaces: "
              << service_prefill_workspaces << '\n'
              << "service_request_parse_image_decode_ms: "
              << service_request_parse_image_decode_ms << '\n'
              << "service_preprocess_ms: " << service_preprocess_ms << '\n'
              << "service_vision_ms: " << service_vision_ms << '\n'
              << "service_embedding_composition_ms: "
              << service_embedding_composition_ms << '\n'
              << "service_language_prefill_calls: "
              << service_timed_prefill_calls << '\n'
              << "service_language_prefill_requests: "
              << service_timed_prefill_requests << '\n'
              << "service_language_prefill_ms: "
              << service_language_prefill_ms << '\n'
              << "service_language_decode_calls: "
              << service_timed_decode_calls << '\n'
              << "service_language_decode_requests: "
              << service_timed_decode_requests << '\n'
              << "service_language_decode_ms: "
              << service_language_decode_ms << '\n'
              << "service_end_to_end_ms: " << service_end_to_end_ms << '\n'
              << "service_serial_prefill_ms: "
              << service_serial_prefill_ms << '\n'
              << "service_batched_prefill_ms: "
              << service_batched_prefill_ms << '\n'
              << "context_positions: " << cpu_context->token_count() << ','
              << cuda_context->position() << '\n'
              << "cpu_cuda_match: " << (matched ? "true" : "false") << '\n';
    return matched ? 0 : 1;
}

int main(int argc, char** argv) {
    std::size_t runs = 1;
    bool runs_seen = false;
    std::vector<char*> arguments{argv[0]};
    for (int index = 1; index < argc; ++index) {
        if (std::string_view(argv[index]) != "--validation-runs") {
            arguments.push_back(argv[index]);
            continue;
        }
        if (runs_seen || index + 1 == argc) {
            std::cerr << "--validation-runs requires one count between 1 and 16\n";
            return 2;
        }
        runs_seen = true;
        const std::string_view value(argv[++index]);
        const auto parsed = std::from_chars(value.data(), value.data() + value.size(), runs);
        if (parsed.ec != std::errc{} || parsed.ptr != value.data() + value.size() ||
            runs == 0 || runs > 16) {
            std::cerr << "validation run count must be between 1 and 16\n";
            return 2;
        }
    }
    const int forwarded_count = static_cast<int>(arguments.size());
    arguments.push_back(nullptr);
    for (std::size_t run = 1; run <= runs; ++run) {
        if (runs > 1) std::cout << "validation_run_begin: " << run << '/' << runs << std::endl;
        int status = 1;
        try {
            // 每轮重建模型、Context、服务和工作区；只复用进程与 CUDA 运行时。
            status = run_validation(forwarded_count, arguments.data());
        } catch (const std::exception& error) {
            std::cerr << "validation run " << run << " threw: " << error.what() << '\n';
        }
        if (runs > 1) std::cout << "validation_run_status: " << run << ' '
                               << (status == 0 ? "PASS" : "FAIL") << std::endl;
        if (status != 0) return status;
    }
    if (runs > 1) std::cout << "validation_runs_passed: " << runs << '\n';
    return 0;
}
