// 数值验收辅助：比较同一输入历史下的两组 logits。
// 保留数值指标与排名差异；不根据 Top-K 命中豁免生成序列差异。
// 验证：cpp_llm_testing_self_test 覆盖有限值、形状和排名边界。
#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <string>
#include <utility>
#include <vector>

namespace cpp_llm_engine::testing {

using RankedLogits = std::vector<std::pair<std::size_t, float>>;

inline bool finite_logits(const std::vector<float>& values) {
    return !values.empty() && std::all_of(values.begin(), values.end(),
        [](float value) { return std::isfinite(value); });
}

inline RankedLogits rank_logits(const std::vector<float>& values, std::size_t count = 5) {
    if (!finite_logits(values)) return {};
    RankedLogits ranked;
    ranked.reserve(values.size());
    for (std::size_t id = 0; id < values.size(); ++id) ranked.emplace_back(id, values[id]);
    count = std::min(count, ranked.size());
    std::partial_sort(ranked.begin(), ranked.begin() + count, ranked.end(),
        [](const auto& left, const auto& right) {
            return left.second != right.second ? left.second > right.second
                                               : left.first < right.first;
        });
    ranked.resize(count);
    return ranked;
}

struct LogitsComparison {
    bool valid = false;
    bool passed = false;
    std::string error;
    double max_abs_error = 0.0;
    double mean_abs_error = 0.0;
    double rmse = 0.0;
    double cosine = 0.0;
    std::size_t top_overlap = 0;
    RankedLogits actual_top;
    RankedLogits reference_top;
};

inline LogitsComparison compare_logits(const std::vector<float>& actual,
                                       const std::vector<float>& reference) {
    LogitsComparison result;
    if (actual.empty() || actual.size() != reference.size()) {
        result.error = "empty logits or vocabulary size mismatch";
        return result;
    }
    if (!finite_logits(actual) || !finite_logits(reference)) {
        result.error = "non-finite logits";
        return result;
    }
    double abs_sum = 0.0, squares = 0.0, dot = 0.0, norm_a = 0.0, norm_b = 0.0;
    for (std::size_t i = 0; i < actual.size(); ++i) {
        const double a = actual[i], b = reference[i];
        const double error = std::abs(a - b);
        result.max_abs_error = std::max(result.max_abs_error, error);
        abs_sum += error;
        squares += error * error;
        dot += a * b;
        norm_a += a * a;
        norm_b += b * b;
    }
    if (norm_a == 0.0 || norm_b == 0.0) {
        result.error = "zero-norm logits cannot define cosine similarity";
        return result;
    }
    result.valid = true;
    result.mean_abs_error = abs_sum / actual.size();
    result.rmse = std::sqrt(squares / actual.size());
    result.cosine = std::clamp(dot / std::sqrt(norm_a * norm_b), -1.0, 1.0);
    result.actual_top = rank_logits(actual);
    result.reference_top = rank_logits(reference);
    for (const auto& candidate : result.actual_top) {
        if (std::any_of(result.reference_top.begin(), result.reference_top.end(),
                [&](const auto& other) { return candidate.first == other.first; })) {
            ++result.top_overlap;
        }
    }
    // 沿用完整量化 Decoder 的既有门槛；不是单算子的通用误差预算。
    result.passed = result.cosine >= 0.998 && result.mean_abs_error <= 0.15 &&
        result.rmse <= 0.20 &&
        result.top_overlap >= std::min<std::size_t>(4, result.actual_top.size());
    return result;
}

}  // namespace cpp_llm_engine::testing
