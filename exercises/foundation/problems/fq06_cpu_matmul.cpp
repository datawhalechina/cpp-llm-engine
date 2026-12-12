/*
FQ06：CPU 矩阵乘法

补全 matmul() 中的 TODO，用三重循环计算 A[M,K] × B[K,N] = C[M,N]。
矩阵按行存储；M 是 A 的行数，K 是 A 的列数与 B 的行数，N 是 B 的列数。
输入检查和清零的输出 c 已提供，只填写计算循环。

示例：A = {1,2,3,4}，B = {5,6,7,8}，两者形状均为 2×2。
结果为 {19,22,43,50}，其中 C[0,0] = 1*5 + 2*7 = 19。
作答：bash exercises/foundation/solve.sh fq06
*/

#include <cstddef>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <vector>

namespace {

std::size_t checked_matrix_size(std::size_t rows, std::size_t cols) {
  if (cols != 0 && rows > std::numeric_limits<std::size_t>::max() / cols) {
    throw std::overflow_error("matrix size overflow");
  }
  return rows * cols;
}

}  // namespace

std::vector<float> matmul(const std::vector<float>& a, std::size_t m, std::size_t k,
                          const std::vector<float>& b, std::size_t n) {
  // Provided: validate sizes before indexing or allocating the output.
  const auto a_size = checked_matrix_size(m, k);
  const auto b_size = checked_matrix_size(k, n);
  const auto c_size = checked_matrix_size(m, n);
  if (a.size() != a_size || b.size() != b_size) {
    throw std::invalid_argument("shape mismatch");
  }
  std::vector<float> c(c_size, 0.0F);
  if (c.empty() || k == 0) return c;

  // TODO: fq06-matmul

  return c;
}

#ifndef FOUNDATION_NO_MAIN
int main() {
  const auto result = matmul({2.0F}, 1, 1, {3.0F}, 1);
  if (result.size() != 1 || result[0] != 6.0F) {
    std::cerr << "1×1 自测失败：[2] 乘 [3] 应得到 [6]。\n";
    return 1;
  }
  const auto matrix_result = matmul({1, 2, 3, 4}, 2, 2, {5, 6, 7, 8}, 2);
  if (matrix_result != std::vector<float>({19, 22, 43, 50})) {
    std::cerr << "2×2 自测失败：期望按行存储的结果 [19, 22, 43, 50]；检查行列索引和累加。\n";
    return 1;
  }
  // Optional: add a non-square matrix self-test.
  std::cout << "1×1 与 2×2 基本自测通过。\n";
  return 0;
}
#endif
