/*
FQ21：配对性能实验

补全 median() 和 run_paired_benchmark()。
预热只执行、不计时；测量顺序交替为基线先、候选先；分别记录耗时并求中位数。
可选 now 参数提供时钟；每次正式调用前后各读取一次，用时间差记录毫秒数。
每次调用都检查两实现的有限返回值，差值超容差抛 std::runtime_error。
空样本、非有限样本、迭代0、负或非有限容差抛 std::invalid_argument。
不以某条路径必须更快为通过标准；测试检查调用顺序、样本和正确性门禁。
作答：bash exercises/foundation/solve.sh fq21
*/
#include <iostream>
#include <stdexcept>
#include <algorithm>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <functional>
#include <utility>
#include <vector>

struct PairedBenchmarkResult {
  std::vector<double> baseline_ms;
  std::vector<double> candidate_ms;
  std::vector<bool> candidate_first;
  double baseline_median_ms = 0.0;
  double candidate_median_ms = 0.0;
};

double median(std::vector<double> values) {
    (void)values;
    // TODO: fq21-median
    throw std::logic_error("请完成 fq21-median");
  }

PairedBenchmarkResult run_paired_benchmark(
    const std::function<double()>& baseline,
    const std::function<double()>& candidate, std::size_t warmup,
    std::size_t iterations, double tolerance,
    const std::function<std::chrono::steady_clock::time_point()>& now = std::chrono::steady_clock::now) {
    (void)baseline; (void)candidate; (void)warmup; (void)iterations; (void)tolerance; (void)now;
    // TODO: fq21-paired
    throw std::logic_error("请完成 fq21-paired");
  }

#ifndef FOUNDATION_NO_MAIN
int main() {
  try {
  std::size_t baseline_calls = 0;
  std::size_t candidate_calls = 0;
  const auto baseline = [&baseline_calls]() {
    ++baseline_calls;
    double sum = 0.0;
    for (int index = 0; index < 1000; ++index) sum += index * 0.5;
    return sum;
  };
  const auto candidate = [&candidate_calls]() {
    ++candidate_calls;
    double sum = 0.0;
    for (int index = 0; index < 1000; ++index) sum += index * 0.5;
    return sum;
  };
  const auto result = run_paired_benchmark(baseline, candidate, 2, 5, 1e-12);
  assert(baseline_calls == 7);
  assert(candidate_calls == 7);
  assert(result.baseline_ms.size() == 5);
  assert(result.candidate_ms.size() == 5);
  assert((result.candidate_first ==
          std::vector<bool>{false, true, false, true, false}));
  assert(result.baseline_median_ms >= 0.0);
  assert(result.candidate_median_ms >= 0.0);
  assert(median({4.0, 1.0, 3.0, 2.0}) == 2.5);

  bool rejected = false;
  try {
    (void)run_paired_benchmark([] { return 1.0; }, [] { return 2.0; }, 0, 1,
                               0.01);
  } catch (const std::runtime_error&) {
    rejected = true;
  }
  assert(rejected);
  bool negative_tolerance_rejected = false;
  try {
    (void)run_paired_benchmark([] { return 1.0; }, [] { return 1.0; }, 0, 1,
                               -0.01);
  } catch (const std::invalid_argument&) {
    negative_tolerance_rejected = true;
  }
  assert(negative_tolerance_rejected);
  return 0;
  } catch (const std::exception& error) {
    std::cerr << "自测失败：" << error.what() << '\n';
    return 1;
  }
}
#endif
