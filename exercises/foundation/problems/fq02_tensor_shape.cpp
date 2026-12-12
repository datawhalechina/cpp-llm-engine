/*
FQ02：形状与元素数量

补全 numel(shape)，返回各维长度的乘积。例如 {2,3,4} 有 3 个维度，共 24 个元素。
先检查整个 shape：为空或含 0 时抛出 std::invalid_argument。
有效形状的乘积超出 std::size_t 范围时，抛出 std::overflow_error。
乘法前可用 std::numeric_limits<std::size_t>::max() / 当前维度判断溢出。

作答：bash exercises/foundation/solve.sh fq02
*/

#include <cstddef>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <vector>

std::size_t numel(const std::vector<std::size_t>& shape) {
  (void)shape;
  std::size_t total = 1;
  // TODO: fq02-numel
  return total;
}

#ifndef FOUNDATION_NO_MAIN
int main() {
  const auto count = numel({2, 3, 4});
  if (count != 24) {
    std::cerr << "形状 {2,3,4} 的元素数应为 24，实际为 " << count << "。\n";
    return 1;
  }
  if (numel({1}) != 1) {
    std::cerr << "形状 {1} 的元素数应为 1。\n";
    return 1;
  }
  std::cout << "元素数量基本自测通过。\n";
  return 0;
}
#endif
