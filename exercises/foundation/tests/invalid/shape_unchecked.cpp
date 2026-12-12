#include <cstddef>
#include <stdexcept>
#include <vector>

std::size_t numel(const std::vector<std::size_t>& shape) {
  if (shape.empty()) throw std::invalid_argument("empty shape");
  for (std::size_t dim : shape) {
    if (dim == 0) throw std::invalid_argument("zero dimension");
  }
  std::size_t total = 1;
  for (std::size_t dim : shape) total *= dim;
  return total;
}
