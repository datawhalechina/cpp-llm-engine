// Regression fixture: the former reference allowed offset + index to wrap.
#include <cstddef>
#include <stdexcept>

struct TensorView {
  float* data = nullptr;
  std::size_t length = 0;
  std::size_t offset = 0;

  float& at(std::size_t index) {
    if (data == nullptr) throw std::logic_error("view has no storage");
    if (index >= length) throw std::out_of_range("view index");
    return data[offset + index];
  }
};
