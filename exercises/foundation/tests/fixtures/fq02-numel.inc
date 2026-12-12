  if (shape.empty()) throw std::invalid_argument("shape must not be empty");
  for (std::size_t dim : shape) {
    if (dim == 0) throw std::invalid_argument("dimension must be positive");
  }
  for (std::size_t dim : shape) {
    if (total > std::numeric_limits<std::size_t>::max() / dim) {
      throw std::overflow_error("shape product overflow");
    }
    total *= dim;
  }
