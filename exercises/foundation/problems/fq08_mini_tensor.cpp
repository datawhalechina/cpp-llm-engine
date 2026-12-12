/*
FQ08：共享存储与切片

补全 at(index) 和 slice(offset,size)。切片共享原数组，根对象销毁后仍可使用。
切片偏移相对于当前张量；at() 返回底层元素的 float 引用。
根张量长度为 0 时抛 std::invalid_argument；允许空切片。
越界访问、非法切片及会溢出的切片范围均抛 std::out_of_range。
内存分配与内部视图构造已提供，只填写两个 TODO。

示例：{0,1,2,3,4,5}.slice(2,3) 表示 {2,3,4}，再次 slice(1,2) 表示 {3,4}。
作答：bash exercises/foundation/solve.sh fq08
选做：在副本中扩展 MiniTensor<T> 并增加整数测试，保留默认 float 版本。
*/

#include <cstddef>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <utility>

class MiniTensor {
 public:
  explicit MiniTensor(std::size_t size) : size_(size) {
    if (size == 0) throw std::invalid_argument("tensor size must not be zero");
    storage_ = std::shared_ptr<float[]>(new float[size](), std::default_delete<float[]>());
  }
  float& at(std::size_t index) {
    if (!storage_) throw std::logic_error("tensor has no storage");
    (void)index;
    (void)size_;
    (void)offset_;
    // TODO: fq08-access
    throw std::logic_error("请完成 MiniTensor::at()");
  }
  MiniTensor slice(std::size_t offset, std::size_t size) const {
    if (!storage_) throw std::logic_error("tensor has no storage");
    (void)offset;
    (void)size;
    // TODO: fq08-slice
    throw std::logic_error("请完成 MiniTensor::slice()");
  }

 private:
  MiniTensor(std::shared_ptr<float[]> storage, std::size_t size, std::size_t offset)
      : storage_(std::move(storage)), size_(size), offset_(offset) {}
  std::shared_ptr<float[]> storage_;
  std::size_t size_ = 0;
  std::size_t offset_ = 0;
};

#ifndef FOUNDATION_NO_MAIN
int main() {
  try {
    MiniTensor root(6);
    for (std::size_t i = 0; i < 6; ++i) root.at(i) = static_cast<float>(i);
    auto view = root.slice(2, 3);
    if (&view.at(0) != &root.at(2) || view.at(2) != 4.0F) {
      std::cerr << "共享切片自测失败：检查偏移与存储是否共享。\n";
      return 1;
    }
    view.at(1) = 30.0F;
    if (root.at(3) != 30.0F) {
      std::cerr << "共享切片自测失败：切片写入应修改原数组。\n";
      return 1;
    }
    auto surviving = [] {
      MiniTensor owner(2);
      owner.at(1) = 9.0F;
      return owner.slice(1, 1);
    }();
    if (surviving.at(0) != 9.0F) {
      std::cerr << "共享切片自测失败：根对象销毁后切片应继续持有数组。\n";
      return 1;
    }
  } catch (const std::exception& error) {
    std::cerr << "共享切片自测失败：" << error.what() << '\n';
    return 1;
  }
  std::cout << "共享切片与生命周期基本自测通过。\n";
  return 0;
}
#endif
