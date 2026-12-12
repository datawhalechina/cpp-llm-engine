#define matmul reference_matmul
#include "../../solutions/fq06_cpu_matmul.cpp"
#undef matmul

std::vector<float> matmul(const std::vector<float>& a, std::size_t m, std::size_t k,
                          const std::vector<float>& b, std::size_t n) {
  try { return reference_matmul(a, m, k, b, n); }
  catch (const std::invalid_argument&) { throw std::runtime_error("wrong exception type"); }
}
