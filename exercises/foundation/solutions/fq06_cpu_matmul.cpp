// Complete reference solution for FQ06.
#include <cassert>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <vector>

std::vector<float> matmul(const std::vector<float>& a, std::size_t m, std::size_t k,
                          const std::vector<float>& b, std::size_t n) {
  const auto checked_product = [](std::size_t x, std::size_t y) {
    if (y != 0 && x > std::numeric_limits<std::size_t>::max() / y) {
      throw std::overflow_error("matrix size overflow");
    }
    return x * y;
  };
  const auto a_size = checked_product(m, k);
  const auto b_size = checked_product(k, n);
  const auto c_size = checked_product(m, n);
  if (a.size() != a_size || b.size() != b_size) throw std::invalid_argument("shape mismatch");
  std::vector<float> c(c_size, 0.0F);
  if (c.empty() || k == 0) return c;
  for (std::size_t row = 0; row < m; ++row) {
    for (std::size_t col = 0; col < n; ++col) {
      for (std::size_t inner = 0; inner < k; ++inner) {
        c[row * n + col] += a[row * k + inner] * b[inner * n + col];
      }
    }
  }
  return c;
}

#ifndef FOUNDATION_NO_MAIN
int main() {
  assert(matmul({2}, 1, 1, {3}, 1) == std::vector<float>({6}));
  assert(matmul({1, 2, 3}, 1, 3, {1, 0, 0, 1, 1, 1}, 2) ==
         std::vector<float>({4, 5}));
  assert(matmul({1, 2, 3}, 3, 1, {4}, 1) ==
         std::vector<float>({4, 8, 12}));
  const auto result = matmul({1, 2, 3, 4}, 2, 2, {5, 6, 7, 8}, 2);
  assert(result == std::vector<float>({19, 22, 43, 50}));
  bool rejected = false;
  try { (void)matmul({1, 2}, 2, 2, {1}, 1); } catch (const std::invalid_argument&) { rejected = true; }
  assert(rejected);
}
#endif
