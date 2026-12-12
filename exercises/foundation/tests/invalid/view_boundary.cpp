#include <cstddef>
#include <limits>
#include <stdexcept>

struct TensorView {
  float* data = nullptr;
  std::size_t length = 0;
  std::size_t offset = 0;

  float& at(std::size_t index) {
    if (data == nullptr) throw std::logic_error("view has no storage");
    if (index > length) throw std::out_of_range("view index");
    if (index > std::numeric_limits<std::size_t>::max() - offset) {
      throw std::overflow_error("view offset overflow");
    }
    return data[offset + index];
  }
};
