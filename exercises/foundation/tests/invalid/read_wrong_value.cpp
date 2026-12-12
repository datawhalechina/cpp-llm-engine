#include <cstddef>
#include <stdexcept>
#include <vector>

float read_checked(const std::vector<float>& values, std::size_t index) {
  if (index >= values.size()) throw std::out_of_range("index");
  return values.front();
}
