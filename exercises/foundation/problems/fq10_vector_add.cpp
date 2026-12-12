/*
FQ10：向量加法

补全 vector_add() 的逐元素加法。输入检查和结果分配已提供。
两输入长度不同抛 std::invalid_argument；空输入返回空数组；保持输入不变。
示例：{1,2}+{3,4} 得到 {4,6}。CUDA 版本为可选扩展，见题库说明。
作答：bash exercises/foundation/solve.sh fq10
*/
#include <iostream>
#include <stdexcept>
#include <cassert>
#include <cstddef>
#include <vector>

std::vector<float> vector_add(const std::vector<float>& left,
                              const std::vector<float>& right) {
    if (left.size() != right.size()) throw std::invalid_argument("vector sizes must match");
    std::vector<float> result(left.size());
    // TODO: fq10-add
    throw std::logic_error("请完成 fq10-add");
  }

#ifndef FOUNDATION_NO_MAIN
int main() {
  try {
  const std::vector<float> left{1.0f, 2.0f, 3.0f};
  const std::vector<float> right{4.0f, 5.0f, 6.0f};
  const auto result = vector_add(left, right);
  assert(result == std::vector<float>({5.0f, 7.0f, 9.0f}));

  bool rejected = false;
  try {
    vector_add({1.0f}, {1.0f, 2.0f});
  } catch (const std::invalid_argument&) {
    rejected = true;
  }
  assert(rejected);
  return 0;
  } catch (const std::exception& error) {
    std::cerr << "自测失败：" << error.what() << '\n';
    return 1;
  }
}
#endif
