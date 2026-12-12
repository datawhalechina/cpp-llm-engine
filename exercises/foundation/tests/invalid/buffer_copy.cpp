#define Buffer ReferenceBuffer
#include "../../solutions/fq01_move_buffer.cpp"
#undef Buffer

class Buffer : public ReferenceBuffer {
 public:
  using ReferenceBuffer::ReferenceBuffer;
  Buffer(const Buffer& other) : ReferenceBuffer(other.size()) {}
  Buffer& operator=(const Buffer& other) {
    ReferenceBuffer::operator=(ReferenceBuffer(other.size()));
    return *this;
  }
  Buffer(Buffer&&) noexcept = default;
  Buffer& operator=(Buffer&&) noexcept = default;
};
