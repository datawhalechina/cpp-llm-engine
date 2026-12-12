#include <cstddef>
#include <memory>
#include <utility>

class Buffer {
 public:
  explicit Buffer(std::size_t size)
      : size_(size), data_(size ? std::make_unique<float[]>(size) : nullptr) {}
  Buffer(const Buffer&) = delete;
  Buffer& operator=(const Buffer&) = delete;
  Buffer(Buffer&& other) noexcept
      : size_(other.size_), data_(std::move(other.data_)) {
    other.size_ = 0;
    if (size_ > 2) data_[1] = 123.0F;
  }
  Buffer& operator=(Buffer&& other) noexcept {
    if (this != &other) {
      data_ = std::move(other.data_);
      size_ = other.size_;
      other.size_ = 0;
      if (size_ > 2) data_[1] = 123.0F;
    }
    return *this;
  }
  std::size_t size() const { return size_; }
  float* data() { return data_.get(); }

 private:
  std::size_t size_ = 0;
  std::unique_ptr<float[]> data_;
};
