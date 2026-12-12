/*
FQ05：安全读取数组

补全 read_checked(values,index)，返回指定位置的原值。
index >= values.size() 时抛 std::out_of_range，输入数组保持不变。
示例：read_checked({1,2,3},1) 返回 2，索引 3 越界。
作答：bash exercises/foundation/solve.sh fq05
*/

#include <cstddef>
#include <iostream>
#include <stdexcept>
#include <vector>

float read_checked(const std::vector<float>& values, std::size_t index) {
  (void)values;
  (void)index;
  // TODO: fq05-read
  throw std::logic_error("请完成 read_checked()");
}

#ifndef FOUNDATION_NO_MAIN
int main() {
  try {
    const std::vector<float> values{1, 2, 3};
    if (read_checked(values, 1) != 2) {
      std::cerr << "读取自测失败：索引1应返回2。\n";
      return 1;
    }
    try { (void)read_checked(values, 3); }
    catch (const std::out_of_range&) {
      std::cout << "读取与越界基本自测通过。\n";
      return 0;
    }
    std::cerr << "读取自测失败：索引3应抛出 std::out_of_range。\n";
  } catch (const std::exception& error) {
    std::cerr << "读取自测失败：" << error.what() << '\n';
  }
  return 1;
}
#endif
