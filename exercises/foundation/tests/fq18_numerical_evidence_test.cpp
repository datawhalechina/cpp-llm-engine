#include "case_runner.h"
#include <algorithm>
#include <cmath>
#include <limits>
#include FOUNDATION_ANSWER_FILE

int main() {
  using foundation_test::require;
  using foundation_test::expect_exception;
  foundation_test::Suite tests("fq18");
  const auto near = [](double actual, double expected) {
    require(std::isfinite(actual) && std::abs(actual - expected) <= 1e-12,
            "期望：" + std::to_string(expected) + "；实际：" + std::to_string(actual));
  };
  tests.run("max_error", [&] { near(max_abs_error({1, -2, 4}, {1, 3, 3}), 5); near(max_abs_error({1, 2}, {1, 2}), 0); });
  tests.run("rmse", [&] { near(root_mean_square_error({1, 2}, {1, 4}), std::sqrt(2.0)); near(root_mean_square_error({-2, 3}, {-2, 3}), 0); });
  tests.run("cosine_directions", [&] {
    near(cosine_similarity({1, 0}, {-1, 0}), -1);
    near(cosine_similarity({1, 0}, {0, 1}), 0);
    near(cosine_similarity({1, 2}, {2, 4}), 1);
  });
  tests.run("softmax_values", [&] {
    const auto p = stable_softmax({1000, 1001});
    require(p.size() == 2, "期望：输出长度等于输入。");
    near(p[0], 1 / (1 + std::exp(1.0))); near(p[1], std::exp(1.0) / (1 + std::exp(1.0)));
    near(p[0] + p[1], 1);
  });
  tests.run("softmax_translation_and_uniform", [&] {
    const auto a = stable_softmax({-1, 0, 1}), b = stable_softmax({999, 1000, 1001});
    require(a.size() == 3 && b.size() == 3, "期望：保留全部元素。");
    for (std::size_t i = 0; i < 3; ++i) near(a[i], b[i]);
    const auto uniform = stable_softmax({7, 7, 7, 7});
    require(uniform.size() == 4, "期望：等值输入保留4个概率。");
    for (double p : uniform) near(p, 0.25);
    const auto one = stable_softmax({-10000}); require(one.size() == 1, "期望：单元素输出。"); near(one[0], 1);
  });
  tests.run("invalid_shapes", [] {
    for (auto function : {max_abs_error, root_mean_square_error, cosine_similarity}) {
      expect_exception<std::invalid_argument>("std::invalid_argument", [&] { function({}, {}); });
      expect_exception<std::invalid_argument>("std::invalid_argument", [&] { function({1}, {1, 2}); });
      expect_exception<std::invalid_argument>("std::invalid_argument", [&] { function({}, {1}); });
    }
    expect_exception<std::invalid_argument>("std::invalid_argument", [] { stable_softmax({}); });
    expect_exception<std::invalid_argument>("std::invalid_argument", [] { cosine_similarity({0}, {1}); });
    expect_exception<std::invalid_argument>("std::invalid_argument", [] { cosine_similarity({1}, {0}); });
  });
  tests.run("nonfinite_inputs", [] {
    for (double invalid : {std::numeric_limits<double>::quiet_NaN(), std::numeric_limits<double>::infinity(), -std::numeric_limits<double>::infinity()}) {
      for (bool left : {false, true}) {
        const std::vector<double> a{left ? invalid : 1.0}, b{left ? 1.0 : invalid};
        for (auto function : {max_abs_error, root_mean_square_error, cosine_similarity}) {
          expect_exception<std::invalid_argument>("std::invalid_argument", [&] { function(a, b); });
        }
      }
      expect_exception<std::invalid_argument>("std::invalid_argument", [&] { stable_softmax({1, invalid}); });
    }
  });
  tests.run("finite_overflow", [] {
    const double huge = std::numeric_limits<double>::max();
    expect_exception<std::overflow_error>("std::overflow_error", [&] { max_abs_error({huge}, {-huge}); });
    expect_exception<std::overflow_error>("std::overflow_error", [&] { root_mean_square_error({huge}, {0}); });
    expect_exception<std::overflow_error>("std::overflow_error", [&] { cosine_similarity({huge}, {huge}); });
  });
  return tests.finish();
}
