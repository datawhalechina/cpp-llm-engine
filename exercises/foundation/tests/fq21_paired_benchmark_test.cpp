#include "case_runner.h"
#include <algorithm>
#include <cmath>
#include <limits>
#include <string>
#include FOUNDATION_ANSWER_FILE

int main() {
  using foundation_test::require;
  using foundation_test::expect_exception;
  foundation_test::Suite tests("fq21");
  tests.run("median", [] {
    require(median({7}) == 7 && median({3, 1, 2}) == 2 && median({4, 1, 3, 2}) == 2.5 && median({-3, -1}) == -2, "期望：排序后处理奇偶中位数。");
    const double max = std::numeric_limits<double>::max();
    require(median({max, max}) == max, "期望：中间两项求均值不溢出。");
    const double tiny = std::numeric_limits<double>::denorm_min();
    require(median({tiny, tiny}) == tiny && median({-max, max}) == 0, "期望：极小样本与相反符号样本的中位数正确。");
  });
  tests.run("invalid_samples", [] {
    expect_exception<std::invalid_argument>("std::invalid_argument", [] { median({}); });
    for (double bad : {std::numeric_limits<double>::quiet_NaN(), std::numeric_limits<double>::infinity()}) {
      expect_exception<std::invalid_argument>("std::invalid_argument", [&] { median({1, bad}); });
    }
  });
  tests.run("calls_order_and_samples", [] {
    std::string calls;
    const auto result = run_paired_benchmark([&] { calls += 'B'; return 3.0; }, [&] { calls += 'C'; return 3.0; }, 2, 5, 0);
    require(calls == "BCBCBCCBBCCBBC", "期望：2轮预热后，5轮交替顺序配对。");
    require(result.candidate_first == std::vector<bool>({false, true, false, true, false}) && result.baseline_ms.size() == 5 && result.candidate_ms.size() == 5, "期望：只记录测量样本与真实顺序。");
    auto a = result.baseline_ms, b = result.candidate_ms; std::sort(a.begin(), a.end()); std::sort(b.begin(), b.end());
    for (double value : a) require(std::isfinite(value) && value >= 0, "期望：基线耗时有限且非负。");
    for (double value : b) require(std::isfinite(value) && value >= 0, "期望：候选耗时有限且非负。");
    require(result.baseline_median_ms == a[2] && result.candidate_median_ms == b[2], "期望：报告各自样本的中位数。");
  });
  tests.run("invalid_configuration", [] {
    int calls = 0;
    const auto work = [&] { ++calls; return 1.0; };
    expect_exception<std::invalid_argument>("std::invalid_argument", [&] { run_paired_benchmark(work, work, 0, 0, 0); });
    for (double tolerance : {-1.0, std::numeric_limits<double>::quiet_NaN(), std::numeric_limits<double>::infinity()}) {
      expect_exception<std::invalid_argument>("std::invalid_argument", [&] { run_paired_benchmark(work, work, 0, 1, tolerance); });
    }
    require(calls == 0, "期望：配置无效时不调用负载。");
  });
  tests.run("controlled_clock", [] {
    const std::vector<int> ticks{0, 2, 10, 15, 20, 21, 30, 34, 40, 43, 50, 56};
    std::size_t index = 0;
    const auto clock = [&] {
      require(index < ticks.size(), "期望：只对正式测量读取时钟。");
      return std::chrono::steady_clock::time_point{} + std::chrono::milliseconds(ticks[index++]);
    };
    const auto result = run_paired_benchmark([] { return 1.0; }, [] { return 1.0; }, 1, 3, 0, clock);
    require(index == ticks.size() && result.baseline_ms == std::vector<double>({2, 4, 3}) &&
            result.candidate_ms == std::vector<double>({5, 1, 6}) &&
            result.baseline_median_ms == 3 && result.candidate_median_ms == 5,
            "期望：记录各次调用的时间差，并按执行身份保存和求中位数。");
  });
  tests.run("correctness_gate", [] {
    for (std::size_t warmup : {0U, 1U}) {
      expect_exception<std::runtime_error>("std::runtime_error", [&] { run_paired_benchmark([] { return 1.0; }, [] { return 2.0; }, warmup, 2, 0.1); });
      for (double bad : {std::numeric_limits<double>::quiet_NaN(), std::numeric_limits<double>::infinity()}) {
        expect_exception<std::runtime_error>("std::runtime_error", [&] { run_paired_benchmark([] { return 1.0; }, [bad] { return bad; }, warmup, 1, 0); });
        expect_exception<std::runtime_error>("std::runtime_error", [&] { run_paired_benchmark([bad] { return bad; }, [] { return 1.0; }, warmup, 1, 0); });
      }
    }
  });
  tests.run("exception_propagation", [] {
    expect_exception<std::out_of_range>("std::out_of_range", [] {
      run_paired_benchmark([]() -> double { throw std::out_of_range("work"); }, [] { return 1.0; }, 0, 1, 0);
    });
  });
  return tests.finish();
}
