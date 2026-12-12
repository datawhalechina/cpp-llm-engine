if (actual.size() != expected.size() || actual.empty()) {
    throw std::invalid_argument("vectors must have the same non-zero size");
  }
  double squared_error = 0.0;
  require_finite(actual);
  require_finite(expected);
  for (std::size_t index = 0; index < actual.size(); ++index) {
    const double difference = actual[index] - expected[index];
    squared_error = finite_result(squared_error + difference * difference);
  }
  return std::sqrt(squared_error / static_cast<double>(actual.size()));
