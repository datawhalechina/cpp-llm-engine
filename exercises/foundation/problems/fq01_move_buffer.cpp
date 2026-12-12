/*
FQ01：仅移动缓冲区

补全 Buffer 的移动构造和移动赋值，转移数组所有权及长度。
移动构造：创建新对象，接管源对象的数组。
移动赋值：已有对象接管另一个对象的数组，unique_ptr 会自动释放目标的旧数组。
移动后源对象 size() 为 0、data() 为空；自移动赋值保持原状。
内存分配和访问接口已提供，只填写两个 TODO。

示例：source 保存 {7,8}，移动给 target 后，target 接管原数组，source 为空。
作答：bash exercises/foundation/solve.sh fq01
*/

#include <cstddef>
#include <iostream>
#include <memory>
#include <utility>

class Buffer {
 public:
  explicit Buffer(std::size_t size)
      : size_(size), data_(size ? std::make_unique<float[]>(size) : nullptr) {}
  Buffer(const Buffer&) = delete;
  Buffer& operator=(const Buffer&) = delete;
  Buffer(Buffer&& other) noexcept {
    (void)other;
    // TODO: fq01-construct
  }
  Buffer& operator=(Buffer&& other) noexcept {
    (void)other;
    // TODO: fq01-assign
    return *this;
  }

  std::size_t size() const { return size_; }
  float* data() { return data_.get(); }

 private:
  std::size_t size_ = 0;
  std::unique_ptr<float[]> data_;
};

#ifndef FOUNDATION_NO_MAIN
int main() {
  Buffer source(2);
  source.data()[0] = 7.0F;
  source.data()[1] = 8.0F;
  float* original = source.data();
  Buffer target(std::move(source));
  if (source.size() != 0 || source.data() != nullptr || target.size() != 2 ||
      target.data() != original || target.data()[0] != 7.0F || target.data()[1] != 8.0F) {
    std::cerr << "移动构造自测失败：目标应接管原数组，源对象应为空。\n";
    return 1;
  }
  Buffer replacement(1);
  replacement = std::move(target);
  if (target.size() != 0 || target.data() != nullptr || replacement.size() != 2 ||
      replacement.data() != original || replacement.data()[1] != 8.0F) {
    std::cerr << "移动赋值自测失败：检查数组和长度是否一起转移。\n";
    return 1;
  }
  std::cout << "移动构造与移动赋值基本自测通过。\n";
  return 0;
}
#endif
