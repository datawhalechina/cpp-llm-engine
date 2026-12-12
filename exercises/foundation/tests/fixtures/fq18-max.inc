if (actual.size() != expected.size() || actual.empty()) {
    throw std::invalid_argument("vectors must have the same non-zero size");
  }
  double result = 0.0;
  require_finite(actual);
  require_finite(expected);
  for (std::size_t index = 0; index < actual.size(); ++index) {
    result = std::max(result, finite_result(std::abs(actual[index] - expected[index])));
  }
  return result;
