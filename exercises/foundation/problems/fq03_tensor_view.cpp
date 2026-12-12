/*
FQ03：借用数组的视图

补全 TensorView::at(index)，返回底层数组 offset + index 处的 float 引用。
依次检查：空指针抛 std::logic_error，index >= length 抛 std::out_of_range，
offset + index 超出 std::size_t 范围时抛 std::overflow_error。
视图只借用数组；有效访问要求调用方保证底层数组足够长且仍存活。

示例：底层为 {0,1,2,3,4,5}，length=3、offset=2 的视图表示 {2,3,4}。
执行 view.at(1)=30 后，底层变为 {0,1,2,30,4,5}。
作答：bash exercises/foundation/solve.sh fq03
*/

#include <cstddef>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <vector>

struct TensorView {
  float* data = nullptr;
  std::size_t length = 0;
  std::size_t offset = 0;

  float& at(std::size_t index) {
    (void)index;
    // TODO: fq03-access
    throw std::logic_error("请完成 TensorView::at()");
  }
};

#ifndef FOUNDATION_NO_MAIN
int main() {
  std::vector<float> storage{0, 1, 2, 3, 4, 5};
  TensorView view{storage.data(), 3, 2};
  try {
    if (&view.at(0) != &storage[2] || view.at(2) != 4.0F) {
      std::cerr << "视图自测失败：检查 offset 与 index 是否一起参与寻址。\n";
      return 1;
    }
    view.at(1) = 30.0F;
    if (storage != std::vector<float>({0, 1, 2, 30, 4, 5})) {
      std::cerr << "视图自测失败：写入应修改底层数组的对应元素。\n";
      return 1;
    }
  } catch (const std::exception& error) {
    std::cerr << "视图自测失败：" << error.what() << '\n';
    return 1;
  }
  std::cout << "视图寻址与写入基本自测通过。\n";
  return 0;
}
#endif
