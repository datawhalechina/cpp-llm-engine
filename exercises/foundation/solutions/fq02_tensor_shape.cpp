// Complete reference solution for FQ02.
#include <cassert>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <vector>

std::size_t numel(const std::vector<std::size_t>& shape) {
  if (shape.empty()) throw std::invalid_argument("shape must not be empty");
  for (std::size_t dim : shape) {
    if (dim == 0) throw std::invalid_argument("dimension must be positive");
  }
  std::size_t total = 1;
  for (std::size_t dim : shape) {
    if (total > std::numeric_limits<std::size_t>::max() / dim) {
      throw std::overflow_error("shape product overflow");
    }
    total *= dim;
  }
  return total;
}

#ifndef FOUNDATION_NO_MAIN
int main() {
  assert(numel({2, 3, 4}) == 24);
  assert(numel({1}) == 1);
  bool zero_rejected = false;
  try { (void)numel({2, 0}); } catch (const std::invalid_argument&) { zero_rejected = true; }
  assert(zero_rejected);
  bool empty_rejected = false;
  try { (void)numel({}); } catch (const std::invalid_argument&) { empty_rejected = true; }
  assert(empty_rejected);
  bool overflow_rejected = false;
  try {
    (void)numel({std::numeric_limits<std::size_t>::max(), 2});
  } catch (const std::overflow_error&) {
    overflow_rejected = true;
  }
  assert(overflow_rejected);
}
#endif
