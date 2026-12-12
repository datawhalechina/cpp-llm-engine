#define matmul reference_matmul
#include "../../solutions/fq06_cpu_matmul.cpp"
#undef matmul

std::vector<float> matmul(const std::vector<float>&, std::size_t m, std::size_t,
                          const std::vector<float>&, std::size_t n) {
  return std::vector<float>(m * n, 0);
}
