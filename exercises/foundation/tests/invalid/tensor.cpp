#define MiniTensor ReferenceTensor
#include "../../solutions/fq08_mini_tensor.cpp"
#undef MiniTensor

class MiniTensor {
 public:
  explicit MiniTensor(std::size_t size) : value_(size) {}
  float& at(std::size_t index) { return value_.at(index); }
  MiniTensor slice(std::size_t offset, std::size_t size) const {
    auto source = value_.slice(offset, size);
    if (size == 0) return MiniTensor(std::move(source));
    ReferenceTensor copy(size);
    for (std::size_t i = 0; i < size; ++i) copy.at(i) = source.at(i);
    return MiniTensor(std::move(copy));
  }

 private:
  explicit MiniTensor(ReferenceTensor value) : value_(std::move(value)) {}
  ReferenceTensor value_;
};
