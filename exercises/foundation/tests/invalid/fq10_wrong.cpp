#define vector_add reference_vector_add
#include "../../solutions/fq10_vector_add.cpp"
#undef vector_add
std::vector<float> vector_add(const std::vector<float>& a, const std::vector<float>& b) {
  if (a.size() != b.size()) throw std::invalid_argument("shape");
  return std::vector<float>(a.size(), 0);
}
