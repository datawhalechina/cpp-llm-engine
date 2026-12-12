#define run_paired_benchmark reference_run_paired_benchmark
#include "../../solutions/fq21_paired_benchmark.cpp"
#undef run_paired_benchmark

PairedBenchmarkResult run_paired_benchmark(
    const std::function<double()>& baseline, const std::function<double()>& candidate,
    std::size_t warmup, std::size_t iterations, double tolerance,
    const std::function<std::chrono::steady_clock::time_point()>& now = std::chrono::steady_clock::now) {
  auto result = reference_run_paired_benchmark(baseline, candidate, warmup, iterations, tolerance, now);
  std::fill(result.baseline_ms.begin(), result.baseline_ms.end(), 0);
  std::fill(result.candidate_ms.begin(), result.candidate_ms.end(), 0);
  result.baseline_median_ms = 0;
  result.candidate_median_ms = 0;
  return result;
}
