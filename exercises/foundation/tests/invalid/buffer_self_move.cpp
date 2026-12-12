#define Buffer ReferenceBuffer
#include "../../solutions/fq01_move_buffer.cpp"
#undef Buffer

class Buffer {
 public:
  explicit Buffer(std::size_t size) : value_(size) {}
  Buffer(const Buffer&) = delete;
  Buffer& operator=(const Buffer&) = delete;
  Buffer(Buffer&&) noexcept = default;
  Buffer& operator=(Buffer&& other) noexcept {
    if (this == &other) value_ = ReferenceBuffer(0);
    else value_ = std::move(other.value_);
    return *this;
  }
  std::size_t size() const { return value_.size(); }
  float* data() { return value_.data(); }

 private:
  ReferenceBuffer value_;
};
