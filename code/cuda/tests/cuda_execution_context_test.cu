// CUDA 执行层：验证 Tensor、Workspace 和 ExecutionContext 的统一边界。
// 职责：覆盖 Tensor 复制、backend 调度、workspace 复用、移动和 shape 错误。
// 通过条件：全部 CHECK 成立，且上层测试不直接创建 DeviceBuffer 或 CUDA stream。
#include "cpp_llm_engine/core/tensor_contract.h"
#include "cpp_llm_engine/cuda/cuda_execution_context.h"
#include "cpp_llm_engine/cuda/cuda_tensor.h"

#include <cuda_runtime_api.h>

#include <array>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <iostream>
#include <limits>
#include <utility>
#include <vector>

#define CHECK(condition)                                                        \
    do {                                                                        \
        if (!(condition)) {                                                     \
            std::cerr << "check failed: " #condition << " at line " << __LINE__ \
                      << '\n';                                                  \
            return 1;                                                           \
        }                                                                       \
    } while (false)

int check_vision_attention(std::size_t batch, std::size_t tokens,
                           std::size_t heads, std::size_t dimension,
                           bool measure = false) {
    using namespace cpp_llm_engine::cuda;
    using cpp_llm_engine::core::DType;
    const std::size_t elements = batch * tokens * heads * dimension;
    std::vector<float> query(elements), key(elements), value(elements);
    for (std::size_t index = 0; index < elements; ++index) {
        query[index] = static_cast<float>(static_cast<int>(index % 19) - 9) * 0.15F;
        key[index] = static_cast<float>(static_cast<int>(index % 23) - 11) * 0.1F;
        value[index] = static_cast<float>(static_cast<int>(index % 17) - 8) * 0.2F +
            static_cast<float>(index / (tokens * heads * dimension));
    }
    std::vector<float> expected(elements);
    if (!measure) {
        std::vector<double> scores(tokens);
        for (std::size_t image = 0; image < batch; ++image) {
            for (std::size_t token = 0; token < tokens; ++token) {
                for (std::size_t head = 0; head < heads; ++head) {
                    const std::size_t row = (image * tokens + token) * heads + head;
                    for (std::size_t other = 0; other < tokens; ++other) {
                        double dot = 0.0;
                        const std::size_t other_row =
                            (image * tokens + other) * heads + head;
                        for (std::size_t d = 0; d < dimension; ++d) {
                            dot += static_cast<double>(query[row * dimension + d]) *
                                key[other_row * dimension + d];
                        }
                        scores[other] = dot / std::sqrt(static_cast<double>(dimension));
                    }
                    const double maximum = *std::max_element(scores.begin(), scores.end());
                    double sum = 0.0;
                    for (double& score : scores) { score = std::exp(score - maximum); sum += score; }
                    for (std::size_t d = 0; d < dimension; ++d) {
                        double result = 0.0;
                        for (std::size_t other = 0; other < tokens; ++other) {
                            const std::size_t other_row =
                                (image * tokens + other) * heads + head;
                            result += scores[other] / sum * value[other_row * dimension + d];
                        }
                        expected[row * dimension + d] = static_cast<float>(result);
                    }
                }
            }
        }
    }
    CudaExecutionContext context;
    CHECK(CudaExecutionContext::create(&context).is_ok());
    CHECK(context.vision_attention_path() == CudaVisionAttentionPath::ThreeStage);
    CudaTensor q, k, v, output;
    const std::vector<std::size_t> shape{batch * tokens, heads, dimension};
    for (auto* tensor : {&q, &k, &v, &output}) {
        CHECK(CudaTensor::create_contiguous(shape, DType::Float32, tensor).is_ok());
    }
    CHECK(context.upload(&q, query.data(), elements * sizeof(float)).is_ok());
    CHECK(context.upload(&k, key.data(), elements * sizeof(float)).is_ok());
    CHECK(context.upload(&v, value.data(), elements * sizeof(float)).is_ok());
    std::vector<float> actual(elements);
    const int runs = measure ? 2 : 1;
    for (int run = 0; run < runs; ++run) {
        for (int order = 0; order < 3; ++order) {
            const int selected = run == 0 ? order : 2 - order;
            const CudaVisionAttentionPath paths[]{
                CudaVisionAttentionPath::ThreeStage,
                CudaVisionAttentionPath::WarpSoftmax,
                CudaVisionAttentionPath::CooperativeThreeStage};
            const char* names[]{"three-stage", "warp-softmax", "cooperative"};
            context.set_vision_attention_path(paths[selected]);
            CHECK(context.vision_attention_batch(q, k, v, batch, tokens, &output).is_ok());
            CHECK(context.synchronize().is_ok());
            const int iterations = measure ? 3 : 1;
            const auto started = std::chrono::steady_clock::now();
            for (int iteration = 0; iteration < iterations; ++iteration) {
                CHECK(context.vision_attention_batch(q, k, v, batch, tokens, &output).is_ok());
            }
            CHECK(context.synchronize().is_ok());
            const double milliseconds = std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - started).count() / iterations;
            CHECK(context.download(output, actual.data(), elements * sizeof(float)).is_ok());
            CHECK(context.synchronize().is_ok());
            if (measure && run == 0 && order == 0) expected = actual;
            float maximum_error = 0.0F;
            for (std::size_t index = 0; index < elements; ++index) {
                CHECK(std::isfinite(actual[index]));
                maximum_error = std::max(maximum_error, std::fabs(actual[index] - expected[index]));
            }
            CHECK(maximum_error <= 2.0e-4F);
            if (measure) {
                std::cout << "vision_attention_ab run=" << run + 1
                          << " path=" << names[selected]
                          << " batch=" << batch << " tokens=" << tokens
                          << " mean_ms=" << milliseconds
                          << " max_error=" << maximum_error << '\n';
            }
        }
    }
    CHECK(!context.vision_attention_batch(q, k, v, batch + 1, tokens, &output).is_ok());
    CHECK(!context.vision_attention_batch(q, k, v, batch, 0, &output).is_ok());
    CHECK(!context.vision_attention_batch(q, k, v, batch, tokens, nullptr).is_ok());
    return 0;
}

int main() {
    using cpp_llm_engine::core::DType;
    using cpp_llm_engine::core::DeviceKind;
    using cpp_llm_engine::cuda::CudaExecutionContext;
    using cpp_llm_engine::cuda::CudaTensor;

    int device_count = 0;
    CHECK(cudaGetDeviceCount(&device_count) == cudaSuccess);
    CHECK(device_count > 0);
    CHECK(check_vision_attention(1, 1, 1, 1) == 0);
    CHECK(check_vision_attention(2, 3, 2, 5) == 0);
    CHECK(check_vision_attention(2, 33, 3, 37) == 0);
    CHECK(check_vision_attention(2, 129, 2, 64) == 0);
    CHECK(check_vision_attention(1, 1024, 12, 64, true) == 0);
    CHECK(check_vision_attention(4, 1024, 12, 64, true) == 0);
    CHECK(!CudaExecutionContext::create(nullptr).is_ok());
    CHECK(!CudaTensor::create_contiguous({}, DType::Float32, nullptr).is_ok());

    CudaTensor invalid_tensor;
    CHECK(!CudaTensor::create_contiguous({}, DType::Float32, &invalid_tensor).is_ok());
    CHECK(!CudaTensor::create_contiguous({2, 0}, DType::Float32, &invalid_tensor).is_ok());
    CHECK(!CudaTensor::create_contiguous({2}, DType::Float16, &invalid_tensor).is_ok());
    CHECK(!CudaTensor::create_contiguous(
        {std::numeric_limits<std::size_t>::max(), 2},
        DType::Float32,
        &invalid_tensor).is_ok());

    CudaExecutionContext context;
    CHECK(CudaExecutionContext::create(&context).is_ok());
    CHECK(context.valid());
    CHECK(context.workspace_capacity_bytes() == 0);
    CHECK(context.workspace_allocation_count() == 0);
    CHECK(context.reserve_workspace(1024).is_ok());
    CHECK(context.workspace_capacity_bytes() == 1024);
    CHECK(context.workspace_allocation_count() == 1);
    CHECK(context.reserve_workspace(512).is_ok());
    CHECK(context.workspace_capacity_bytes() == 1024);
    CHECK(context.workspace_allocation_count() == 1);
    CHECK(context.reserve_workspace(2048).is_ok());
    CHECK(context.workspace_capacity_bytes() == 2048);
    CHECK(context.workspace_allocation_count() == 2);

    constexpr std::size_t elements = 257;
    std::array<float, elements> lhs_host{};
    std::array<float, elements> rhs_host{};
    std::array<float, elements> output_host{};
    for (std::size_t index = 0; index < elements; ++index) {
        lhs_host[index] = static_cast<float>(index);
        rhs_host[index] = 0.5F * static_cast<float>(index);
    }

    CudaTensor lhs;
    CudaTensor rhs;
    CudaTensor output;
    CHECK(CudaTensor::create_contiguous({elements}, DType::Float32, &lhs).is_ok());
    CHECK(CudaTensor::create_contiguous({elements}, DType::Float32, &rhs).is_ok());
    CHECK(CudaTensor::create_contiguous({elements}, DType::Float32, &output).is_ok());
    CHECK(lhs.contract().device == DeviceKind::CUDA);
    CHECK(lhs.contract().strides == std::vector<std::size_t>{1});
    CHECK(lhs.size_bytes() == sizeof(lhs_host));
    CHECK(!context.upload(&lhs, lhs_host.data(), sizeof(lhs_host) - 1).is_ok());
    CHECK(context.upload(&lhs, lhs_host.data(), sizeof(lhs_host)).is_ok());
    CHECK(context.upload(&rhs, rhs_host.data(), sizeof(rhs_host)).is_ok());
    CHECK(context.vector_add(lhs, rhs, &output).is_ok());
    CHECK(context.download(output, output_host.data(), sizeof(output_host)).is_ok());
    CHECK(context.synchronize().is_ok());
    for (std::size_t index = 0; index < elements; ++index) {
        CHECK(output_host[index] == lhs_host[index] + rhs_host[index]);
    }

    CudaTensor copied;
    CHECK(CudaTensor::create_contiguous({elements}, DType::Float32, &copied).is_ok());
    CHECK(context.copy(output, &copied).is_ok());
    output_host.fill(0.0F);
    CHECK(context.download(copied, output_host.data(), sizeof(output_host)).is_ok());
    CHECK(context.synchronize().is_ok());
    for (std::size_t index = 0; index < elements; ++index) {
        CHECK(output_host[index] == lhs_host[index] + rhs_host[index]);
    }
    CHECK(!context.copy(output, nullptr).is_ok());

    CudaTensor row_a;
    CudaTensor row_b;
    CudaTensor row_c;
    CudaTensor batch;
    for (CudaTensor* row : {&row_a, &row_b, &row_c}) {
        CHECK(CudaTensor::create_contiguous({4}, DType::Float32, row).is_ok());
    }
    CHECK(CudaTensor::create_contiguous({3, 4}, DType::Float32, &batch).is_ok());
    const std::array<float, 4> row_a_host{1, 2, 3, 4};
    const std::array<float, 4> row_b_host{5, 6, 7, 8};
    const std::array<float, 4> row_c_host{9, 10, 11, 12};
    CHECK(context.upload(&row_a, row_a_host.data(), sizeof(row_a_host)).is_ok());
    CHECK(context.upload(&row_b, row_b_host.data(), sizeof(row_b_host)).is_ok());
    CHECK(context.upload(&row_c, row_c_host.data(), sizeof(row_c_host)).is_ok());
    CHECK(context.row_pointer_table_count() == 0);
    CHECK(context.pack_rows({&row_a, &row_b, &row_c}, &batch).is_ok());
    CHECK(context.row_pointer_table_count() == 1);
    std::array<float, 12> batch_host{};
    CHECK(context.download(batch, batch_host.data(), sizeof(batch_host)).is_ok());
    CHECK(context.synchronize().is_ok());
    CHECK((batch_host == std::array<float, 12>{
        1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12}));

    const std::array<float, 12> replacement_batch{
        12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1};
    CHECK(context.upload(
        &batch, replacement_batch.data(), sizeof(replacement_batch)).is_ok());
    CHECK(context.unpack_rows(batch, {&row_a, &row_b, &row_c}).is_ok());
    CHECK(context.row_pointer_table_count() == 1);
    std::array<float, 4> unpacked_a{};
    std::array<float, 4> unpacked_b{};
    std::array<float, 4> unpacked_c{};
    CHECK(context.download(row_a, unpacked_a.data(), sizeof(unpacked_a)).is_ok());
    CHECK(context.download(row_b, unpacked_b.data(), sizeof(unpacked_b)).is_ok());
    CHECK(context.download(row_c, unpacked_c.data(), sizeof(unpacked_c)).is_ok());
    CHECK(context.synchronize().is_ok());
    CHECK((unpacked_a == std::array<float, 4>{12, 11, 10, 9}));
    CHECK((unpacked_b == std::array<float, 4>{8, 7, 6, 5}));
    CHECK((unpacked_c == std::array<float, 4>{4, 3, 2, 1}));
    CHECK(!context.pack_rows({&row_a, &row_b}, &batch).is_ok());
    CHECK(!context.unpack_rows(batch, {&row_a, nullptr, &row_c}).is_ok());

    // 临时指针数组退出作用域后，上传源仍由缓存持有；缓存增长不移动其数据。
    std::vector<CudaTensor> queued_batches(32);
    std::vector<std::array<float, 12>> queued_results(32);
    for (auto& queued : queued_batches) {
        CHECK(CudaTensor::create_contiguous({3, 4}, DType::Float32, &queued).is_ok());
    }
    for (std::size_t iteration = 0; iteration < queued_batches.size(); ++iteration) {
        std::vector<const CudaTensor*> temporary_rows{&row_a, &row_b, &row_c};
        std::rotate(temporary_rows.begin(),
                    temporary_rows.begin() + iteration % 3, temporary_rows.end());
        CHECK(context.pack_rows(temporary_rows, &queued_batches[iteration]).is_ok());
    }
    for (std::size_t iteration = 0; iteration < queued_batches.size(); ++iteration) {
        CHECK(context.download(queued_batches[iteration], queued_results[iteration].data(),
                               sizeof(queued_results[iteration])).is_ok());
    }
    CHECK(context.synchronize().is_ok());
    CHECK(context.row_pointer_table_count() == 3);
    for (std::size_t iteration = 0; iteration < queued_results.size(); ++iteration) {
        for (std::size_t row = 0; row < 3; ++row) {
            for (std::size_t column = 0; column < 4; ++column) {
                const std::size_t source_row = (row + iteration % 3) % 3;
                CHECK(queued_results[iteration][row * 4 + column] ==
                      replacement_batch[source_row * 4 + column]);
            }
        }
    }

    CudaTensor gathered;
    CudaTensor scattered;
    CHECK(CudaTensor::create_contiguous({2, 4}, DType::Float32, &gathered).is_ok());
    CHECK(CudaTensor::create_contiguous({3, 4}, DType::Float32, &scattered).is_ok());
    CHECK(context.gather_rows(batch, {2, 0}, &gathered).is_ok());
    CHECK(context.zero(&scattered).is_ok());
    CHECK(context.weighted_scatter_add_rows(
        gathered, {1, 2}, {0.5F, 2.0F}, &scattered).is_ok());
    std::array<float, 12> scattered_host{};
    CHECK(context.download(
        scattered, scattered_host.data(), sizeof(scattered_host)).is_ok());
    CHECK(context.synchronize().is_ok());
    CHECK((scattered_host == std::array<float, 12>{
        0, 0, 0, 0, 2, 1.5F, 1, 0.5F, 24, 22, 20, 18}));
    CHECK(!context.gather_rows(batch, {3}, &gathered).is_ok());
    CHECK(!context.weighted_scatter_add_rows(
        gathered, {1, 1}, {1.0F, 1.0F}, &scattered).is_ok());

    CudaTensor wrong_shape;
    CHECK(CudaTensor::create_contiguous({256}, DType::Float32, &wrong_shape).is_ok());
    CHECK(!context.copy(output, &wrong_shape).is_ok());
    CHECK(!context.vector_add(lhs, wrong_shape, &output).is_ok());
    CHECK(!context.vector_add(lhs, rhs, nullptr).is_ok());

    CudaTensor matrix_lhs;
    CudaTensor matrix_rhs;
    CudaTensor matrix_output;
    CHECK(CudaTensor::create_contiguous({2, 3}, DType::Float32, &matrix_lhs).is_ok());
    CHECK(CudaTensor::create_contiguous({3, 2}, DType::Float32, &matrix_rhs).is_ok());
    CHECK(CudaTensor::create_contiguous({2, 2}, DType::Float32, &matrix_output).is_ok());
    const std::array<float, 6> matrix_lhs_host{1, 2, 3, 4, 5, 6};
    const std::array<float, 6> matrix_rhs_host{7, 8, 9, 10, 11, 12};
    std::array<float, 4> matrix_output_host{};
    CHECK(context.upload(
        &matrix_lhs, matrix_lhs_host.data(), sizeof(matrix_lhs_host)).is_ok());
    CHECK(context.upload(
        &matrix_rhs, matrix_rhs_host.data(), sizeof(matrix_rhs_host)).is_ok());
    CHECK(context.matmul(matrix_lhs, matrix_rhs, &matrix_output).is_ok());
    CHECK(context.download(
        matrix_output, matrix_output_host.data(), sizeof(matrix_output_host)).is_ok());
    CHECK(context.synchronize().is_ok());
    CHECK((matrix_output_host == std::array<float, 4>{58, 64, 139, 154}));
    CHECK(!context.matmul(matrix_lhs, wrong_shape, &matrix_output).is_ok());

    CudaExecutionContext moved(std::move(context));
    CHECK(!context.valid());
    CHECK(moved.valid());
    CHECK(moved.workspace_capacity_bytes() == 2048);
    CHECK(moved.workspace_allocation_count() == 2);
    CHECK(!context.synchronize().is_ok());
    CHECK(moved.synchronize().is_ok());
    return 0;
}

#undef CHECK
