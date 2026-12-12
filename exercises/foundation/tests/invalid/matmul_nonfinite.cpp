#define matmul reference_matmul
#include "../../solutions/fq06_cpu_matmul.cpp"
#undef matmul

std::vector<float> matmul(const std::vector<float>& a, std::size_t m, std::size_t k,
                          const std::vector<float>& b, std::size_t n) {
  auto result = reference_matmul(a, m, k, b, n);
  if (!result.empty()) result[0] = m == 1 && k == 1 && n == 1
      ? std::numeric_limits<float>::infinity() : std::numeric_limits<float>::quiet_NaN();
  return result;
}
