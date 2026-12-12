#include <cstddef>
#include <memory>
#include <stdexcept>
#include <utility>

class MiniTensor {
 public:
  explicit MiniTensor(std::size_t size) : size_(size) {
    if (size == 0) throw std::invalid_argument("zero size");
    owner_ = std::shared_ptr<float[]>(new float[size](), std::default_delete<float[]>());
    borrowed_ = owner_;
  }
  float& at(std::size_t index) {
    if (index >= size_) throw std::out_of_range("index");
    auto storage = borrowed_.lock();
    if (!storage) throw std::logic_error("borrowed view outlived storage");
    return storage[offset_ + index];
  }
  MiniTensor slice(std::size_t offset, std::size_t size) const {
    if (offset > size_ || size > size_ - offset) throw std::out_of_range("slice");
    return MiniTensor(borrowed_, size, offset_ + offset);
  }

 private:
  MiniTensor(std::weak_ptr<float[]> borrowed, std::size_t size, std::size_t offset)
      : borrowed_(std::move(borrowed)), size_(size), offset_(offset) {}
  std::shared_ptr<float[]> owner_;
  std::weak_ptr<float[]> borrowed_;
  std::size_t size_ = 0;
  std::size_t offset_ = 0;
};
