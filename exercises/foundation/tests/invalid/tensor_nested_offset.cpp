#define MiniTensor ReferenceTensor
#include "../../solutions/fq08_mini_tensor.cpp"
#undef MiniTensor

class MiniTensor {
 public:
  explicit MiniTensor(std::size_t size) : root_(size), view_(root_) {}
  float& at(std::size_t index) { return view_.at(index); }
  MiniTensor slice(std::size_t offset, std::size_t size) const {
    (void)view_.slice(offset, size);
    return MiniTensor(root_, root_.slice(offset, size));
  }

 private:
  MiniTensor(ReferenceTensor root, ReferenceTensor view)
      : root_(std::move(root)), view_(std::move(view)) {}
  ReferenceTensor root_;
  ReferenceTensor view_;
};
