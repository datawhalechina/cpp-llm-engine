/*
FQ12：临时工作区

补全构造函数与 at(index)，创建独占 float 数组的工作区。
构造长度为0时抛 std::invalid_argument；新数组的元素均为0。
at() 返回对应元素的引用，越界或访问移动后的空对象抛 std::out_of_range。
访问失败后，原有数据仍可使用。移动操作和自动释放已提供。
示例：创建长度3的工作区，at(1)=5 后读回5；at(3) 越界。
作答：bash exercises/foundation/solve.sh fq12
*/

#include <cstddef>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <utility>

class Workspace {
 public:
  explicit Workspace(std::size_t size) {
    (void)size;
    // TODO: fq12-create
    throw std::logic_error("请完成 Workspace 构造函数");
  }
  Workspace(const Workspace&) = delete;
  Workspace& operator=(const Workspace&) = delete;
  Workspace(Workspace&& other) noexcept
      : storage_(std::move(other.storage_)), size_(other.size_) { other.size_ = 0; }
  Workspace& operator=(Workspace&& other) noexcept {
    if (this != &other) {
      storage_ = std::move(other.storage_);
      size_ = other.size_;
      other.size_ = 0;
    }
    return *this;
  }
  std::size_t size() const { return size_; }
  bool valid() const { return storage_ != nullptr; }
  float& at(std::size_t index) {
    (void)index;
    // TODO: fq12-access
    throw std::logic_error("请完成 Workspace::at()");
  }

 private:
  std::unique_ptr<float[]> storage_;
  std::size_t size_ = 0;
};

#ifndef FOUNDATION_NO_MAIN
int main() {
  try {
    Workspace workspace(3);
    workspace.at(1) = 5;
    Workspace moved(std::move(workspace));
    if (workspace.valid() || workspace.size() != 0 || moved.at(1) != 5) {
      std::cerr << "工作区自测失败：移动应转移数据并清空源对象。\n";
      return 1;
    }
    try { (void)moved.at(3); }
    catch (const std::out_of_range&) {
      if (moved.at(1) == 5) {
        std::cout << "工作区分配、移动与边界基本自测通过。\n";
        return 0;
      }
    }
    std::cerr << "工作区自测失败：越界访问应报错并保留原数据。\n";
  } catch (const std::exception& error) {
    std::cerr << "工作区自测失败：" << error.what() << '\n';
  }
  return 1;
}
#endif
