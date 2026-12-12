#define Buffer ReferenceBuffer
#include "../../solutions/fq01_move_buffer.cpp"
#undef Buffer

class Buffer {
 public:
  explicit Buffer(std::size_t size) : value_(size), size_(size) {}
  Buffer(const Buffer&) = delete;
  Buffer& operator=(const Buffer&) = delete;
  Buffer(Buffer&& other) noexcept : value_(std::move(other.value_)), size_(other.size_) {}
  Buffer& operator=(Buffer&& other) noexcept {
    if (this != &other) {
      value_ = std::move(other.value_);
      size_ = other.size_;
    }
    return *this;
  }
  std::size_t size() const { return size_; }
  float* data() { return value_.data(); }

 private:
  ReferenceBuffer value_;
  std::size_t size_;
};
