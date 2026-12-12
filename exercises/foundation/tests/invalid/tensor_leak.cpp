// Shared values and lifetimes work, but the no-op deleter leaks the array.
#include <cstddef>
#include <memory>
#include <stdexcept>
#include <utility>

class MiniTensor {
 public:
  explicit MiniTensor(std::size_t size) : size_(size) {
    if (size == 0) throw std::invalid_argument("zero size");
    storage_ = std::shared_ptr<float[]>(new float[size](), [](float*) {});
  }
  float& at(std::size_t index) {
    if (index >= size_) throw std::out_of_range("index");
    return storage_[offset_ + index];
  }
  MiniTensor slice(std::size_t offset, std::size_t size) const {
    if (offset > size_ || size > size_ - offset) throw std::out_of_range("slice");
    return MiniTensor(storage_, size, offset_ + offset);
  }

 private:
  MiniTensor(std::shared_ptr<float[]> storage, std::size_t size, std::size_t offset)
      : storage_(std::move(storage)), size_(size), offset_(offset) {}
  std::shared_ptr<float[]> storage_;
  std::size_t size_ = 0;
  std::size_t offset_ = 0;
};
