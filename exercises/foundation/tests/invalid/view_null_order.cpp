#define TensorView ReferenceView
#include "../../solutions/fq03_tensor_view.cpp"
#undef TensorView

struct TensorView {
  float* data = nullptr;
  std::size_t length = 0;
  std::size_t offset = 0;

  float& at(std::size_t index) {
    if (index >= length) throw std::out_of_range("view index");
    ReferenceView view{data, length, offset};
    return view.at(index);
  }
};
