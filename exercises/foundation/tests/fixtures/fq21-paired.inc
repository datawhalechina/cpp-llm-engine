if (iterations == 0) throw std::invalid_argument("iterations must not be zero");
  if (!std::isfinite(tolerance) || tolerance < 0.0) throw std::invalid_argument("tolerance must not be negative");
  for (std::size_t index = 0; index < warmup; ++index) {
    const double left = baseline(), right = candidate();
    if (!std::isfinite(left) || !std::isfinite(right) || std::abs(left - right) > tolerance) {
      throw std::runtime_error("warmup correctness gate");
    }
  }

  PairedBenchmarkResult result;
  auto measure = [&now](const std::function<double()>& workload) {
    const auto start = now();
    const double value = workload();
    const auto stop = now();
    const double elapsed =
        std::chrono::duration<double, std::milli>(stop - start).count();
    return std::pair<double, double>{value, elapsed};
  };

  for (std::size_t index = 0; index < iterations; ++index) {
    const bool candidate_first = index % 2 == 1;
    result.candidate_first.push_back(candidate_first);
    std::pair<double, double> baseline_sample;
    std::pair<double, double> candidate_sample;
    if (candidate_first) {
      candidate_sample = measure(candidate);
      baseline_sample = measure(baseline);
    } else {
      baseline_sample = measure(baseline);
      candidate_sample = measure(candidate);
    }
    if (!std::isfinite(baseline_sample.first) || !std::isfinite(candidate_sample.first) ||
        std::abs(baseline_sample.first - candidate_sample.first) > tolerance) {
      throw std::runtime_error("candidate failed the correctness gate");
    }
    result.baseline_ms.push_back(baseline_sample.second);
    result.candidate_ms.push_back(candidate_sample.second);
  }
  result.baseline_median_ms = median(result.baseline_ms);
  result.candidate_median_ms = median(result.candidate_ms);
  return result;
