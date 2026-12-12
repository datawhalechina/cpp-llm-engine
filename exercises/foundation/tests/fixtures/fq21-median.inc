if (values.empty()) throw std::invalid_argument("samples must not be empty");
  for (double value : values) if (!std::isfinite(value)) throw std::invalid_argument("samples must be finite");
  std::sort(values.begin(), values.end());
  const std::size_t middle = values.size() / 2;
  if (values.size() % 2 == 1) return values[middle];
  const double a = values[middle - 1], b = values[middle];
  return std::signbit(a) == std::signbit(b) ? a + (b - a) / 2.0 : (a + b) / 2.0;
