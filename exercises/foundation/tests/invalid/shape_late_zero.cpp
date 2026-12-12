// Regression fixture: the former reference checked zeros during multiplication.
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <vector>

std::size_t numel(const std::vector<std::size_t>& shape) {
  if (shape.empty()) throw std::invalid_argument("empty shape");
  std::size_t total = 1;
  for (std::size_t dim : shape) {
    if (dim == 0) throw std::invalid_argument("zero dimension");
    if (total > std::numeric_limits<std::size_t>::max() / dim) {
      throw std::overflow_error("shape product overflow");
    }
    total *= dim;
  }
  return total;
}
