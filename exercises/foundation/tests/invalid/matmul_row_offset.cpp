#define matmul reference_matmul
#include "../../solutions/fq06_cpu_matmul.cpp"
#undef matmul

std::vector<float> matmul(const std::vector<float>& a, std::size_t m, std::size_t k,
                          const std::vector<float>& b, std::size_t n) {
  auto result = reference_matmul(a, m, k, b, n);
  if (m == 2 && n == 2) {
    result[2] = result[0];
    result[3] = result[1];
  }
  return result;
}
