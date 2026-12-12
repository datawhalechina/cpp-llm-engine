// Chapter 05：验证教学 INT8、GGUF 量化 Linear 及 backend policy。
// 每个用例只覆盖一种格式的一项可命名行为，便于定位解码、执行或策略错误。
// 固定 payload 提供独立期望值，可用的 AVX2 实现再与 scalar reference 对照。
// 验证入口：bash code/chapter05_quantization/scripts/run.sh。
#include "chapter05_quantization/dequantize_op.h"
#include "chapter05_quantization/linear_layer.h"
#include "chapter05_quantization/quantized_linear.h"
#include "chapter05_quantization/quantized_linear_policy.h"
#include "chapter05_quantization/q4k_dequantize.h"
#include "chapter05_quantization/q4k_linear.h"
#include "chapter05_quantization/q3k_dequantize.h"
#include "chapter05_quantization/q3k_linear.h"
#include "chapter05_quantization/q5_0_dequantize.h"
#include "chapter05_quantization/q5_0_linear.h"
#include "chapter05_quantization/q5_1_dequantize.h"
#include "chapter05_quantization/q5_1_linear.h"
#include "chapter05_quantization/q5k_linear.h"
#include "chapter05_quantization/q6k_dequantize.h"
#include "chapter05_quantization/q6k_linear.h"
#include "chapter05_quantization/q8_0_dequantize.h"
#include "chapter05_quantization/q8_0_linear.h"
#include "cpp_llm_engine/testing/test.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <string>
#include <vector>

namespace {

std::vector<std::uint8_t> make_q8_0_block() {
    std::vector<std::uint8_t> block(chapter05_quantization::kQ8_0BlockBytes, 0);
    block[0] = 0x00;
    block[1] = 0x38;  // little-endian half 0.5
    for (std::size_t i = 0; i < chapter05_quantization::kQ8_0BlockElements; ++i) {
        block[2 + i] = static_cast<std::uint8_t>(
            static_cast<std::int8_t>(static_cast<int>(i) - 16));
    }
    return block;
}

std::vector<std::uint8_t> make_q3k_block() {
    std::vector<std::uint8_t> block(chapter05_quantization::kQ3KBlockBytes, 0);
    block[108] = 0x00;
    block[109] = 0x3c;  // global scale 1.0
    return block;
}

std::vector<std::uint8_t> make_q5_1_block() {
    std::vector<std::uint8_t> block(chapter05_quantization::kQ5_1BlockBytes, 0);
    block[0] = 0x00;
    block[1] = 0x38;  // scale 0.5
    block[2] = 0x00;
    block[3] = 0x3c;  // minimum 1.0
    for (std::size_t i = 8; i < block.size(); ++i) block[i] = 0x21;
    return block;
}

std::vector<std::uint8_t> make_q5_0_unit_block() {
    std::vector<std::uint8_t> block(chapter05_quantization::kQ5_0BlockBytes, 0);
    block[0] = 0x00;
    block[1] = 0x3c;  // scale 1.0
    for (std::size_t i = 2; i < 6; ++i) block[i] = 0xff;
    for (std::size_t i = 6; i < block.size(); ++i) block[i] = 0x11;
    return block;
}

std::vector<std::uint8_t> make_q5k_unit_block() {
    std::vector<std::uint8_t> block(chapter05_quantization::kQ5KBlockBytes, 0);
    block[0] = 0x00;
    block[1] = 0x3c;  // super-block scale 1.0
    for (std::size_t i = 0; i < 4; ++i) block[4 + i] = 1;
    for (std::size_t i = 0; i < 4; ++i) block[12 + i] = 1;
    for (std::size_t i = 48; i < block.size(); ++i) block[i] = 0x11;
    return block;
}

std::vector<std::uint8_t> make_unit_q4k_block() {
    std::vector<std::uint8_t> block(chapter05_quantization::kQ4KBlockBytes, 0);
    block[0] = 0x00;
    block[1] = 0x3c;  // little-endian half 1.0
    for (std::size_t i = 4; i < 12; ++i) block[i] = 1;
    for (std::size_t i = 12; i < block.size(); ++i) block[i] = 0x11;
    return block;
}

std::vector<std::uint8_t> make_q6k_block() {
    std::vector<std::uint8_t> block(chapter05_quantization::kQ6KBlockBytes, 0);
    block[0] = 0x21;
    block[32] = 0x43;
    block[128] = 0x39;
    for (std::size_t i = 192; i < 208; ++i) block[i] = 1;
    block[208] = 0x00;
    block[209] = 0x3c;  // little-endian half 1.0
    return block;
}

bool near(float lhs, float rhs, float tolerance = 1e-3f) {
    return std::abs(lhs - rhs) < tolerance;
}

}  // namespace

int main() {
    using namespace chapter05_quantization;

    cpp_llm_engine::testing::TestSuite suite("chapter05_quantization");
    suite.run("Tensor rejects invalid dimensions and quantization scales", [&] {
        const auto max_size = std::numeric_limits<std::size_t>::max();
        CPP_LLM_CHECK(suite, !Tensor::from_float(0, 1, {}).ready());
        CPP_LLM_CHECK(suite, !Tensor::from_float(max_size, 2, {}).ready());
        CPP_LLM_CHECK(suite, !Tensor::from_int8(1, 1, {1}, 0.0f).ready());
        CPP_LLM_CHECK(suite, !Tensor::from_int8(
            1, 1, {1}, std::numeric_limits<float>::infinity()).ready());
        CPP_LLM_CHECK(suite, !Tensor::from_int8(
            1, 1, {1}, std::numeric_limits<float>::quiet_NaN()).ready());
    });

    suite.run("INT8 teaching path matches Float32 reference", [&] {
        const Tensor quantized = Tensor::from_int8(2, 2, {1, 2, 3, 4}, 0.1f);
        CPP_LLM_REQUIRE(suite, quantized.ready());
        CPP_LLM_CHECK(suite, quantized.is_int8());
        CPP_LLM_CHECK(suite, near(quantized.at(0, 0), 0.1f, 1e-5f));
        CPP_LLM_CHECK(suite, near(quantized.at(1, 1), 0.4f, 1e-5f));
        const Tensor dequantized = DequantizeOp{}.forward(quantized);
        CPP_LLM_REQUIRE(suite, dequantized.ready());
        CPP_LLM_CHECK(suite, near(dequantized.at(0, 0), 0.1f, 1e-5f));

        const Tensor input = Tensor::from_float(2, 2, {1.0f, 2.0f, 3.0f, 4.0f});
        const Tensor reference_output = LinearLayer(2, 2).forward(input);
        const Tensor quantized_output = QuantizedLinear(2, 2, 0.1f).forward(input);
        CPP_LLM_REQUIRE(suite, reference_output.ready());
        CPP_LLM_REQUIRE(suite, quantized_output.ready());
        CPP_LLM_CHECK(suite, reference_output.same_shape(quantized_output));
        CPP_LLM_CHECK(suite, near(reference_output.at(0, 0), quantized_output.at(0, 0), 1e-5f));
        CPP_LLM_CHECK(suite, near(reference_output.at(1, 1), quantized_output.at(1, 1), 1e-5f));
    });

    suite.run("INT8 weight generation rounds fractional values", [&] {
        const QuantizedLinear linear(1, 2, 0.15f);
        CPP_LLM_REQUIRE(suite, linear.ready());
        CPP_LLM_CHECK(suite, linear.quantized_weight().at_int8(0, 0) == 1);
        CPP_LLM_CHECK(suite, linear.quantized_weight().at_int8(0, 1) == 1);
        CPP_LLM_CHECK(suite, near(linear.quantized_weight().at(0, 0), 0.15f));
    });

    suite.run("INT8 weight generation rounds half values away from zero", [&] {
        const QuantizedLinear linear(1, 1, 0.2f);
        CPP_LLM_REQUIRE(suite, linear.ready());
        CPP_LLM_CHECK(suite, linear.quantized_weight().at_int8(0, 0) == 1);
    });

    suite.run("INT8 weight generation saturates before integer conversion", [&] {
        for (const float scale : {0.0001f, std::numeric_limits<float>::denorm_min()}) {
            const QuantizedLinear linear(1, 2, scale);
            CPP_LLM_REQUIRE(suite, linear.ready());
            CPP_LLM_CHECK(suite, linear.quantized_weight().at_int8(0, 0) == 127);
            CPP_LLM_CHECK(suite, linear.quantized_weight().at_int8(0, 1) == 127);
        }
    });

    suite.run("INT8 Linear rejects invalid scales before generating weights", [&] {
        const Tensor input = Tensor::from_float(1, 1, {1.0f});
        for (const float scale : {
                 0.0f, -0.1f, std::numeric_limits<float>::infinity(),
                 -std::numeric_limits<float>::infinity(),
                 std::numeric_limits<float>::quiet_NaN()}) {
            const QuantizedLinear linear(1, 1, scale);
            CPP_LLM_CHECK(suite, !linear.ready());
            CPP_LLM_CHECK(suite, !linear.quantized_weight().ready());
            CPP_LLM_CHECK(suite, !linear.forward(input).ready());
        }
    });

    suite.run("INT8 Linear rejects invalid dimensions before allocation", [&] {
        const auto max_size = std::numeric_limits<std::size_t>::max();
        CPP_LLM_CHECK(suite, !QuantizedLinear(0, 1).ready());
        CPP_LLM_CHECK(suite, !QuantizedLinear(1, 0).ready());
        CPP_LLM_CHECK(suite, !QuantizedLinear(0, max_size).ready());
        CPP_LLM_CHECK(suite, !QuantizedLinear(max_size, 2).ready());
        CPP_LLM_CHECK(suite, !QuantizedLinear(2, max_size).ready());
    });

    suite.run("INT8 Linear uses rounded weights in its output", [&] {
        const QuantizedLinear linear(2, 1, 0.15f);
        const Tensor input = Tensor::from_float(2, 2, {1.0f, 2.0f, -1.0f, -2.0f});
        const Tensor output = linear.forward(input);
        CPP_LLM_REQUIRE(suite, output.ready());
        CPP_LLM_CHECK(suite, near(output.at(0, 0), 0.45f));
        CPP_LLM_CHECK(suite, near(output.at(1, 0), -0.45f));
    });

    suite.run("Q3_K block decoding and policy match fixed golden", [&] {
        const auto weights = make_q3k_block();
        std::vector<float> decoded;
        std::string error;
        CPP_LLM_REQUIRE(suite, dequantize_q3_k(
            weights.data(), weights.size(), kQ3KBlockElements, &decoded, &error));
        CPP_LLM_REQUIRE(suite, decoded.size() == kQ3KBlockElements);
        CPP_LLM_CHECK(suite, std::all_of(decoded.begin(), decoded.end(), [](float value) {
            return near(value, 128.0f, 1e-5f);
        }));

        const std::vector<float> input(kQ3KBlockElements, 1.0f);
        std::vector<float> reference;
        CPP_LLM_REQUIRE(suite, Q3KLinearReference::forward(
            weights.data(), weights.size(), 1, kQ3KBlockElements,
            input, &reference, &error));
        std::vector<float> output(1, 0.0f);
        const cpp_llm_engine::core::LinearRequest request{
            weights.data(), weights.size(), input.data(), input.size(),
            output.data(), output.size(), 1, kQ3KBlockElements,
            cpp_llm_engine::core::WeightFormat::Q3K};
        CPP_LLM_REQUIRE(suite, compute_quantized_linear(request, {}).is_ok());
        CPP_LLM_CHECK(suite, near(reference[0], 32768.0f));
        CPP_LLM_CHECK(suite, near(output[0], reference[0]));

        std::vector<float> batch_input(kQ3KBlockElements * 2, 1.0F);
        std::fill(batch_input.begin() + kQ3KBlockElements,
                  batch_input.end(), 0.5F);
        std::vector<float> batch_output(2, 0.0F);
        const cpp_llm_engine::core::LinearBatchRequest batch_request{
            weights.data(), weights.size(), batch_input.data(),
            batch_input.size(), batch_output.data(), batch_output.size(),
            2, 1, kQ3KBlockElements,
            cpp_llm_engine::core::WeightFormat::Q3K};
        CPP_LLM_REQUIRE(
            suite, compute_quantized_linear_batch(batch_request, {}).is_ok());
        CPP_LLM_CHECK(suite, near(batch_output[0], 32768.0F));
        CPP_LLM_CHECK(suite, near(batch_output[1], 16384.0F));
    });

    suite.run("Q5_0 signed block and policy match fixed golden", [&] {
        const auto weights = make_q5_0_unit_block();
        std::vector<float> decoded;
        std::string error;
        CPP_LLM_REQUIRE(suite, dequantize_q5_0(
            weights.data(), weights.size(), kQ5_0BlockElements,
            &decoded, &error));
        CPP_LLM_REQUIRE(suite, decoded.size() == kQ5_0BlockElements);
        CPP_LLM_CHECK(suite, std::all_of(
            decoded.begin(), decoded.end(), [](float value) {
                return near(value, 1.0F, 1.0e-5F);
            }));
        const std::vector<float> input(kQ5_0BlockElements, 1.0F);
        std::vector<float> output(1, 0.0F);
        const cpp_llm_engine::core::LinearRequest request{
            weights.data(), weights.size(), input.data(), input.size(),
            output.data(), output.size(), 1, kQ5_0BlockElements,
            cpp_llm_engine::core::WeightFormat::Q5_0};
        CPP_LLM_REQUIRE(suite, compute_quantized_linear(request, {}).is_ok());
        CPP_LLM_CHECK(suite, near(output[0], 32.0F));
    });

    suite.run("Q5_1 block decoding and policy match fixed golden", [&] {
        const auto weights = make_q5_1_block();
        std::vector<float> decoded;
        std::string error;
        CPP_LLM_REQUIRE(suite, dequantize_q5_1(
            weights.data(), weights.size(), kQ5_1BlockElements, &decoded, &error));
        CPP_LLM_REQUIRE(suite, decoded.size() == kQ5_1BlockElements);
        CPP_LLM_CHECK(suite, near(decoded.front(), 1.5f));
        CPP_LLM_CHECK(suite, near(decoded[15], 1.5f));
        CPP_LLM_CHECK(suite, near(decoded[16], 2.0f));
        CPP_LLM_CHECK(suite, near(decoded.back(), 2.0f));

        const std::vector<float> input(kQ5_1BlockElements, 1.0f);
        std::vector<float> reference;
        CPP_LLM_REQUIRE(suite, Q5_1LinearReference::forward(
            weights.data(), weights.size(), 1, kQ5_1BlockElements,
            input, &reference, &error));
        std::vector<float> output(1, 0.0f);
        const cpp_llm_engine::core::LinearRequest request{
            weights.data(), weights.size(), input.data(), input.size(),
            output.data(), output.size(), 1, kQ5_1BlockElements,
            cpp_llm_engine::core::WeightFormat::Q5_1};
        CPP_LLM_REQUIRE(suite, compute_quantized_linear(request, {}).is_ok());
        CPP_LLM_CHECK(suite, near(reference[0], 56.0f));
        CPP_LLM_CHECK(suite, near(output[0], reference[0]));
    });

    suite.run("Q5_K grouped scales and policy match fixed golden", [&] {
        const auto weights = make_q5k_unit_block();
        const std::vector<float> input(kQ5KBlockElements, 1.0f);
        std::vector<float> output(1, 0.0f);
        const cpp_llm_engine::core::LinearRequest request{
            weights.data(), weights.size(), input.data(), input.size(),
            output.data(), output.size(), 1, kQ5KBlockElements,
            cpp_llm_engine::core::WeightFormat::Q5K};
        CPP_LLM_REQUIRE(suite, compute_quantized_linear(request, {}).is_ok());
        CPP_LLM_CHECK(suite, near(output[0], 256.0f));

        std::vector<float> batch_input(kQ5KBlockElements * 2, 1.0F);
        std::fill(batch_input.begin() + kQ5KBlockElements,
                  batch_input.end(), 0.5F);
        std::vector<float> batch_output(2, 0.0F);
        const cpp_llm_engine::core::LinearBatchRequest batch_request{
            weights.data(), weights.size(), batch_input.data(),
            batch_input.size(), batch_output.data(), batch_output.size(),
            2, 1, kQ5KBlockElements,
            cpp_llm_engine::core::WeightFormat::Q5K};
        CPP_LLM_REQUIRE(
            suite, compute_quantized_linear_batch(batch_request, {}).is_ok());
        CPP_LLM_CHECK(suite, near(batch_output[0], 256.0F));
        CPP_LLM_CHECK(suite, near(batch_output[1], 128.0F));

        auto high_bit_weights = weights;
        high_bit_weights[16] = 0x01;
        const cpp_llm_engine::core::LinearRequest high_bit_request{
            high_bit_weights.data(), high_bit_weights.size(), input.data(), input.size(),
            output.data(), output.size(), 1, kQ5KBlockElements,
            cpp_llm_engine::core::WeightFormat::Q5K};
        CPP_LLM_REQUIRE(suite, compute_quantized_linear(high_bit_request, {}).is_ok());
        CPP_LLM_CHECK(suite, near(output[0], 272.0f));
    });

    suite.run("Q8_0 block decoding matches fixed values", [&] {
        const auto block = make_q8_0_block();
        std::vector<float> output;
        std::string error;
        CPP_LLM_REQUIRE(suite, dequantize_q8_0(
            block.data(), block.size(), kQ8_0BlockElements, &output, &error));
        CPP_LLM_REQUIRE(suite, output.size() == kQ8_0BlockElements);
        CPP_LLM_CHECK(suite, near(output.front(), -8.0f, 1e-5f));
        CPP_LLM_CHECK(suite, near(output[16], 0.0f, 1e-5f));
        CPP_LLM_CHECK(suite, near(output.back(), 7.5f, 1e-5f));
    });

    suite.run("Q8_0 fused Linear and scalar policy match reference", [&] {
        const auto block = make_q8_0_block();
        std::vector<std::uint8_t> weights(kQ8_0BlockBytes * 2, 0);
        std::copy(block.begin(), block.end(), weights.begin());
        std::copy(block.begin(), block.end(), weights.begin() + kQ8_0BlockBytes);
        weights[kQ8_0BlockBytes] = 0x00;
        weights[kQ8_0BlockBytes + 1] = 0x3c;
        const std::vector<float> input(kQ8_0BlockElements, 2.0f);
        std::vector<float> reference;
        std::vector<float> fused;
        std::string error;
        CPP_LLM_REQUIRE(suite, Q8_0LinearReference::forward(
            weights.data(), weights.size(), 2, 32, input, &reference, &error));
        CPP_LLM_REQUIRE(suite, Q8_0LinearFused::forward(
            weights.data(), weights.size(), 2, 32, input, &fused, &error));
        CPP_LLM_CHECK(suite, reference == fused);
        CPP_LLM_CHECK(suite, near(reference[0], -16.0f, 1e-5f));
        CPP_LLM_CHECK(suite, near(reference[1], -32.0f, 1e-5f));

        std::vector<float> output(2, 0.0f);
        const cpp_llm_engine::core::LinearRequest request{
            weights.data(), weights.size(), input.data(), input.size(),
            output.data(), output.size(), 2, 32,
            cpp_llm_engine::core::WeightFormat::Q8_0};
        CPP_LLM_REQUIRE(suite, compute_quantized_linear(request, {}).is_ok());
        CPP_LLM_CHECK(suite, output == reference);
    });

    suite.run("Q8_0 rejects malformed payload and unavailable AVX2", [&] {
        const auto block = make_q8_0_block();
        std::vector<float> output;
        std::string error;
        CPP_LLM_CHECK(suite, !dequantize_q8_0(
            block.data(), block.size() - 1, 32, &output, &error));
        CPP_LLM_CHECK(suite, error == "Q8_0 byte count does not match block count");
        const QuantizedLinearPolicy missing_avx2{
            QuantizedLinearBackendKind::ScalarFused,
            QuantizedLinearBackendKind::ScalarFused,
            QuantizedLinearBackendKind::Avx2Fused};
        const auto status = validate_quantized_linear_policy(missing_avx2);
        CPP_LLM_CHECK(suite, !status.is_ok());
        CPP_LLM_CHECK(suite, status.message() == "Q8_0 AVX2 backend is unavailable");
    });

    suite.run("Q4_K block decoding and fused Linear match reference", [&] {
        const auto weights = make_unit_q4k_block();
        std::vector<float> decoded;
        std::string error;
        CPP_LLM_REQUIRE(suite, dequantize_q4_k(
            weights.data(), weights.size(), 256, &decoded, &error));
        CPP_LLM_REQUIRE(suite, decoded.size() == 256);
        CPP_LLM_CHECK(suite, std::all_of(decoded.begin(), decoded.end(), [](float value) {
            return near(value, 1.0f, 1e-5f);
        }));
        const std::vector<float> input(256, 2.0f);
        std::vector<float> reference;
        std::vector<float> fused;
        CPP_LLM_REQUIRE(suite, Q4KLinearReference::forward(
            weights.data(), weights.size(), 1, 256, input, &reference, &error));
        CPP_LLM_REQUIRE(suite, Q4KLinearFused::forward(
            weights.data(), weights.size(), 1, 256, input, &fused, &error));
        CPP_LLM_CHECK(suite, near(reference[0], 512.0f));
        CPP_LLM_CHECK(suite, near(fused[0], reference[0]));
    });

    suite.run("Q4_K scalar policy executes and rejects invalid selection", [&] {
        const auto weights = make_unit_q4k_block();
        const std::vector<float> input(256, 2.0f);
        std::vector<float> output(1, 0.0f);
        const cpp_llm_engine::core::LinearRequest request{
            weights.data(), weights.size(), input.data(), input.size(),
            output.data(), output.size(), 1, 256,
            cpp_llm_engine::core::WeightFormat::Q4K};
        CPP_LLM_REQUIRE(suite, compute_quantized_linear(request, {}).is_ok());
        CPP_LLM_CHECK(suite, near(output[0], 512.0f));
        const QuantizedLinearPolicy missing_avx2{
            QuantizedLinearBackendKind::Avx2Fused,
            QuantizedLinearBackendKind::ScalarFused};
        CPP_LLM_CHECK(suite, !validate_quantized_linear_policy(missing_avx2).is_ok());
        const QuantizedLinearPolicy invalid{
            static_cast<QuantizedLinearBackendKind>(255),
            QuantizedLinearBackendKind::ScalarFused};
        const auto invalid_status = compute_quantized_linear(request, invalid);
        CPP_LLM_CHECK(suite, !invalid_status.is_ok());
        CPP_LLM_CHECK(suite, invalid_status.message() == "Q4_K backend kind is invalid");
    });

    suite.run("Q4_K multi-block Linear and malformed payload are distinguished", [&] {
        const auto block = make_unit_q4k_block();
        std::vector<std::uint8_t> weights(block.size() * 2, 0);
        std::copy(block.begin(), block.end(), weights.begin());
        std::copy(block.begin(), block.end(), weights.begin() + block.size());
        weights[block.size() + 1] = 0x40;
        const std::vector<float> input(512, 1.0f);
        std::vector<float> reference;
        std::vector<float> fused;
        std::string error;
        CPP_LLM_REQUIRE(suite, Q4KLinearReference::forward(
            weights.data(), weights.size(), 1, 512, input, &reference, &error));
        CPP_LLM_REQUIRE(suite, Q4KLinearFused::forward(
            weights.data(), weights.size(), 1, 512, input, &fused, &error));
        CPP_LLM_CHECK(suite, near(reference[0], 768.0f));
        CPP_LLM_CHECK(suite, near(fused[0], reference[0]));
        std::vector<float> rejected;
        const std::vector<float> overflow_input(256, 1.0f);
        CPP_LLM_CHECK(suite, !Q4KLinearFused::forward(
            block.data(), block.size(), std::numeric_limits<std::size_t>::max(),
            256, overflow_input, &rejected, &error));
        CPP_LLM_CHECK(suite, error == "Q4_K Linear payload is too large");
    });

#ifdef CHAPTER05_HAS_AVX2
    suite.run("Q4_K AVX2 matches scalar reference when supported", [&] {
        if (!q4k_avx2_supported()) return;
        auto weights = make_unit_q4k_block();
        weights[1] = 0x38;
        weights[3] = 0x34;
        for (std::size_t i = 0; i < 12; ++i) {
            weights[4 + i] = static_cast<std::uint8_t>(3 + i * 7);
        }
        for (std::size_t i = 0; i < 128; ++i) {
            weights[16 + i] = static_cast<std::uint8_t>((i * 29 + 11) & 0xff);
        }
        std::vector<float> input(256, 0.0f);
        for (std::size_t i = 0; i < input.size(); ++i) {
            input[i] = static_cast<float>(static_cast<int>(i % 17) - 8) / 7.0f;
        }
        std::vector<float> reference;
        std::vector<float> avx2;
        std::string error;
        CPP_LLM_REQUIRE(suite, Q4KLinearReference::forward(
            weights.data(), weights.size(), 1, 256, input, &reference, &error));
        CPP_LLM_REQUIRE(suite, Q4KLinearAvx2::forward(
            weights.data(), weights.size(), 1, 256, input, &avx2, &error));
        CPP_LLM_CHECK(suite, near(avx2[0], reference[0], 1e-2f));
    });
#endif

    suite.run("Q6_K block decoding rejects malformed payload", [&] {
        const auto block = make_q6k_block();
        std::vector<float> output;
        std::string error;
        CPP_LLM_REQUIRE(suite, dequantize_q6_k(
            block.data(), block.size(), 256, &output, &error));
        CPP_LLM_CHECK(suite, near(output[0], -15.0f, 1e-5f));
        CPP_LLM_CHECK(suite, near(output[32], 3.0f, 1e-5f));
        CPP_LLM_CHECK(suite, near(output[64], 18.0f, 1e-5f));
        CPP_LLM_CHECK(suite, near(output[96], -28.0f, 1e-5f));
        CPP_LLM_CHECK(suite, near(output[127], -32.0f, 1e-5f));
        CPP_LLM_CHECK(suite, !dequantize_q6_k(
            block.data(), block.size() - 1, 256, &output, &error));
        CPP_LLM_CHECK(suite, error == "Q6_K byte count does not match block count");
    });

    suite.run("Q6_K fused Linear and scalar policy match reference", [&] {
        const auto weights = make_q6k_block();
        const std::vector<float> input(256, 1.0f);
        std::vector<float> reference;
        std::vector<float> fused;
        std::string error;
        CPP_LLM_REQUIRE(suite, Q6KLinearReference::forward(
            weights.data(), weights.size(), 1, 256, input, &reference, &error));
        CPP_LLM_REQUIRE(suite, Q6KLinearFused::forward(
            weights.data(), weights.size(), 1, 256, input, &fused, &error));
        CPP_LLM_CHECK(suite, near(reference[0], -8086.0f));
        CPP_LLM_CHECK(suite, near(fused[0], reference[0]));
        std::vector<float> output(1, 0.0f);
        const cpp_llm_engine::core::LinearRequest request{
            weights.data(), weights.size(), input.data(), input.size(),
            output.data(), output.size(), 1, 256,
            cpp_llm_engine::core::WeightFormat::Q6K};
        CPP_LLM_REQUIRE(suite, compute_quantized_linear(request, {}).is_ok());
        CPP_LLM_CHECK(suite, near(output[0], reference[0]));
    });

#ifdef CHAPTER05_HAS_AVX2
    suite.run("Q6_K AVX2 matches scalar reference when supported", [&] {
        if (!q6k_avx2_supported()) return;
        const auto weights = make_q6k_block();
        const std::vector<float> input(256, 1.0f);
        std::vector<float> reference;
        std::vector<float> avx2;
        std::string error;
        CPP_LLM_REQUIRE(suite, Q6KLinearReference::forward(
            weights.data(), weights.size(), 1, 256, input, &reference, &error));
        CPP_LLM_REQUIRE(suite, Q6KLinearAvx2::forward(
            weights.data(), weights.size(), 1, 256, input, &avx2, &error));
        CPP_LLM_CHECK(suite, near(avx2[0], reference[0]));
    });
#endif

    return suite.finish();
}
