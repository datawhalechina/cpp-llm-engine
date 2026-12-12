#define MiniTensor ReferenceTensor
#include "../../solutions/fq08_mini_tensor.cpp"
#undef MiniTensor

class MiniTensor {
 public:
  explicit MiniTensor(std::size_t size) : value_(size) {}
  float& at(std::size_t index) { (void)index; return value_.at(0); }
  MiniTensor slice(std::size_t offset, std::size_t size) const {
    return MiniTensor(value_.slice(offset, size));
  }

 private:
  explicit MiniTensor(ReferenceTensor value) : value_(std::move(value)) {}
  ReferenceTensor value_;
};
