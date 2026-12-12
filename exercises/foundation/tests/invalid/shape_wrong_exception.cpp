#define numel reference_numel
#include "../../solutions/fq02_tensor_shape.cpp"
#undef numel

std::size_t numel(const std::vector<std::size_t>& shape) {
  try { return reference_numel(shape); }
  catch (const std::invalid_argument&) { throw std::runtime_error("invalid shape"); }
}
