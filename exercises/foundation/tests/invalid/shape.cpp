#define numel reference_numel
#include "../../solutions/fq02_tensor_shape.cpp"
#undef numel

std::size_t numel(const std::vector<std::size_t>& shape) {
  (void)reference_numel(shape);
  return shape.size();
}
